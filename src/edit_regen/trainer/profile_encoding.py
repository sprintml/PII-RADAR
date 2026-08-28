"""Trainer for profile representation encoding models."""

from pathlib import Path

import torch

from transformers import Trainer
from transformers.trainer import TRAINING_ARGS_NAME

from src.edit_regen.models.checkpoints import (
    load_model_checkpoint,
    save_model_checkpoint,
)

from .reporting import (
    ProfileReportBatch,
    ProfileReportingStrategy,
    ReportingStrategy,
)
from .sampling import PrecomputedLengthGroupedSamplerMixin


class ProfileEncodingTrainer(PrecomputedLengthGroupedSamplerMixin, Trainer):
    """Preserve standard Trainer loss behavior and report profile accuracy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reporting_strategy: ReportingStrategy[ProfileReportBatch] = (
            ProfileReportingStrategy()
        )

    def _adapter_model(self, model=None):
        """Return the unwrapped model that owns the adapter checkpoint API."""
        wrapped_model = self.model if model is None else model
        unwrapped_model = self.accelerator.unwrap_model(
            wrapped_model,
            keep_torch_compile=False,
        )
        if not callable(getattr(unwrapped_model, "checkpoint_state_dict", None)):
            raise TypeError(
                "ProfileEncodingTrainer requires a model exposing "
                "checkpoint_state_dict()"
            )
        if not callable(getattr(unwrapped_model, "checkpoint_metadata", None)):
            raise TypeError(
                "ProfileEncodingTrainer requires a model exposing "
                "checkpoint_metadata()"
            )
        return unwrapped_model

    def _save(self, output_dir=None, state_dict=None):
        """Save only the trainable profile stack in each Trainer checkpoint."""
        del state_dict  # A full Trainer state dict includes the frozen decoder.
        output_path = Path(output_dir or self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        save_model_checkpoint(self._adapter_model(), output_path)

        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_path)
        elif (
            self.data_collator is not None
            and getattr(self.data_collator, "tokenizer", None) is not None
        ):
            self.data_collator.tokenizer.save_pretrained(output_path)
        torch.save(self.args, output_path / TRAINING_ARGS_NAME)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        """Restore a metadata-validated profile adapter Trainer checkpoint."""
        load_model_checkpoint(
            self._adapter_model(model),
            resume_from_checkpoint,
        )

    def _load_best_model(self):
        """Restore the selected best adapter without loading frozen LLM state."""
        if self.state.best_model_checkpoint is None:
            return
        self._load_from_checkpoint(
            self.state.best_model_checkpoint,
            model=self.model_wrapped,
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
        labels = model_inputs.get("labels")
        attention_mask = model_inputs.get("attention_mask")
        should_capture = (
            labels is not None
            and self._reporting_strategy.should_capture(trainer=self, model=model)
        )

        result = super().compute_loss(
            model,
            model_inputs,
            return_outputs=return_outputs or should_capture,
            num_items_in_batch=num_items_in_batch,
        )
        if return_outputs or should_capture:
            loss, outputs = result
        else:
            return result

        if should_capture:
            self._reporting_strategy.capture(
                trainer=self,
                model=model,
                batch=ProfileReportBatch(
                    outputs=outputs,
                    labels=labels,
                    attention_mask=attention_mask,
                ),
            )
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        self._reporting_strategy.flush(trainer=self, logs=logs)
        super().log(logs, start_time)
