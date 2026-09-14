"""Specialized trainer for regenerative language models."""

from collections.abc import Mapping

from transformers import Trainer

from .reporting import ReportingStrategy, ReGenReportBatch, ReGenReportingStrategy
from .sampling import PrecomputedLengthGroupedSamplerMixin
from .vae_profile_encoding import kl_beta_for_step, total_training_steps

REPLACEMENT_LOSS_REDUCTIONS = ("target_tokens", "profiles")


class ReGenTrainer(PrecomputedLengthGroupedSamplerMixin, Trainer):
    """Trainer that optimizes a weighted combination of three model losses.

    ``replacement_loss_reduction`` names what the CTC term is averaged over.
    The model returns it per replacement target token, which is what ReGen and
    the warmup train on; ``profiles`` turns it back into each profile's summed
    span NLL averaged over the batch's profiles, the CE VAE's convention, so
    the CTC reconstruction presets' KL beta means what it means there. A model
    that trains its own posterior returns ``kl_loss``, and the ramped beta
    weighs it into the objective here.
    """

    def __init__(
        self,
        *args,
        lambda_copy: float = 1.0,
        lambda_edit: float = 1.0,
        lambda_token: float = 1.0,
        replacement_loss_reduction: str = "target_tokens",
        **kwargs,
    ):
        if replacement_loss_reduction not in REPLACEMENT_LOSS_REDUCTIONS:
            raise ValueError(
                "replacement_loss_reduction must be one of "
                f"{REPLACEMENT_LOSS_REDUCTIONS}; got {replacement_loss_reduction!r}"
            )
        super().__init__(*args, **kwargs)
        # ReGenLM.forward accepts **kwargs for model compatibility, not because
        # this trainer's mean loss handles Trainer's num_items_in_batch.
        self.model_accepts_loss_kwargs = False
        self.lambda_copy = lambda_copy
        self.lambda_edit = lambda_edit
        self.lambda_token = lambda_token
        self.replacement_loss_reduction = replacement_loss_reduction
        self._reporting_strategy: ReportingStrategy[ReGenReportBatch] = (
            ReGenReportingStrategy()
        )

    def _copy_token_id(self, model) -> int | None:
        """Resolve the copy token through distributed wrappers when necessary."""
        sources = (
            model,
            getattr(model, "module", None),
            getattr(self, "model", None),
            getattr(self, "processing_class", None),
        )
        for source in sources:
            copy_token_id = getattr(source, "copy_token_id", None)
            if copy_token_id is not None:
                return int(copy_token_id)
        return None

    def kl_beta(self, model) -> float:
        """The KL coefficient of this step: ramped while training, its maximum otherwise."""
        if not model.training:
            return float(self.args.vae_kl_beta_max)
        return kl_beta_for_step(
            self.state.global_step,
            total_training_steps(self.state, self.args),
            self.args.vae_kl_warmup_ratio,
            self.args.vae_kl_beta_max,
        )

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        model_inputs = dict(inputs)
        model_inputs.pop("other_fields", None)
        if not self.lambda_token:
            # Detection only. Weighting the CTC term by zero would still walk
            # its graph backwards every step; not asking for it does not.
            model_inputs["compute_replacement_loss"] = False
        outputs = model(**model_inputs)
        if isinstance(outputs, Mapping):
            get_loss, get_optional = outputs.__getitem__, outputs.get
        else:
            get_loss = lambda name: getattr(outputs, name)
            get_optional = lambda name: getattr(outputs, name, None)
        copy_loss = get_loss("copy_loss")
        edit_loss = get_loss("edit_loss")
        token_loss = get_loss("token_loss")
        replacement_loss = token_loss
        if self.replacement_loss_reduction == "profiles":
            # Per target token -> summed over the batch's spans -> per profile.
            # A microbatch without spans has target_tokens 0 and a
            # graph-connected zero, which this keeps.
            replacement_loss = (
                token_loss * get_loss("target_tokens") / model_inputs["input_ids"].shape[0]
            )
        loss = self.lambda_copy * copy_loss
        loss += self.lambda_edit * edit_loss
        if self.lambda_token:
            loss += self.lambda_token * replacement_loss
        kl_loss = get_optional("kl_loss")
        kl_beta = None
        if kl_loss is not None:
            kl_beta = self.kl_beta(model)
            loss = loss + kl_beta * kl_loss

        if self._reporting_strategy.should_capture(trainer=self, model=model):
            self._reporting_strategy.capture(
                trainer=self,
                model=model,
                batch=ReGenReportBatch(
                    model_inputs=model_inputs,
                    outputs=outputs,
                    copy_token_id=self._copy_token_id(model),
                    # Reported per target token whatever the trained reduction,
                    # so `ctc_loss` stays comparable across recipes and with
                    # the validation diagnostic.
                    token_loss=token_loss,
                    kl_beta=kl_beta,
                ),
            )

        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        self._reporting_strategy.flush(trainer=self, logs=logs)
        super().log(logs, start_time)
