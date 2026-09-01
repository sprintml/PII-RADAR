"""Specialized trainer for regenerative language models."""

from collections.abc import Mapping

from transformers import Trainer

from .reporting import ReportingStrategy, ReGenReportBatch, ReGenReportingStrategy
from .sampling import PrecomputedLengthGroupedSamplerMixin


class ReGenTrainer(PrecomputedLengthGroupedSamplerMixin, Trainer):
    """Trainer that optimizes a weighted combination of three model losses."""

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

    def _token_loss(
        self,
        outputs,
        *,
        model,
        model_inputs,
        other_fields,
    ):
        """Return the token/replacement loss used by the ReGen objective."""
        del model, model_inputs, other_fields
        if isinstance(outputs, Mapping):
            return outputs["token_loss"]
        return outputs.token_loss

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        model_inputs = dict(inputs)
        other_fields = model_inputs.pop("other_fields", {})
        outputs = model(**model_inputs)
        get_loss = (
            outputs.__getitem__
            if isinstance(outputs, Mapping)
            else lambda name: getattr(outputs, name)
        )
        copy_loss = get_loss("copy_loss")
        edit_loss = get_loss("edit_loss")
        token_loss = self._token_loss(
            outputs,
            model=model,
            model_inputs=model_inputs,
            other_fields=other_fields,
        )
        loss = self.lambda_copy * copy_loss
        loss += self.lambda_edit * edit_loss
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
