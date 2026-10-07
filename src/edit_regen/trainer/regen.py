"""Specialized trainer for regenerative language models."""

from collections.abc import Mapping

from transformers import Trainer

from .reporting import ReportingStrategy, ReGenReportBatch, ReGenReportingStrategy
from .sampling import PrecomputedLengthGroupedSamplerMixin


class ReGenTrainer(PrecomputedLengthGroupedSamplerMixin, Trainer):
    """Trainer that optimizes a weighted combination of three model losses.

    The replacement term -- CTC, or the left-to-right CE ablation -- comes back
    from the model per replacement target token and is weighed in as is.
    """

    def __init__(
        self,
        *args,
        lambda_copy: float = 1.0,
        lambda_edit: float = 1.0,
        lambda_token: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # ReGenLM.forward accepts **kwargs for model compatibility, not because
        # this trainer's mean loss handles Trainer's num_items_in_batch.
        self.model_accepts_loss_kwargs = False
        self.lambda_copy = lambda_copy
        self.lambda_edit = lambda_edit
        self.lambda_token = lambda_token
        objective = getattr(self.model, "objective", None)
        self._reporting_strategy: ReportingStrategy[ReGenReportBatch] = (
            ReGenReportingStrategy()
            if objective is None
            else ReGenReportingStrategy(token_loss_name=objective.log_name)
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
            get_loss = outputs.__getitem__
        else:
            get_loss = lambda name: getattr(outputs, name)
        copy_loss = get_loss("copy_loss")
        edit_loss = get_loss("edit_loss")
        token_loss = get_loss("token_loss")
        loss = self.lambda_copy * copy_loss
        loss += self.lambda_edit * edit_loss
        if self.lambda_token:
            loss += self.lambda_token * token_loss

        if self._reporting_strategy.should_capture(trainer=self, model=model):
            self._reporting_strategy.capture(
                trainer=self,
                model=model,
                batch=ReGenReportBatch(
                    model_inputs=model_inputs,
                    outputs=outputs,
                    copy_token_id=self._copy_token_id(model),
                    token_loss=token_loss,
                ),
            )

        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        self._reporting_strategy.flush(trainer=self, logs=logs)
        super().log(logs, start_time)
