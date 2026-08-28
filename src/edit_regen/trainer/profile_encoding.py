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
        self._validate_trainable_parameter_dtypes()
        self._reporting_strategy: ReportingStrategy[ProfileReportBatch] = (
            ProfileReportingStrategy()
        )

    def _validate_trainable_parameter_dtypes(self) -> None:
        """Require every parameter exposed to the optimizer to remain FP32."""
        non_fp32 = [
            name
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad and parameter.dtype is not torch.float32
        ]
        if non_fp32:
            raise ValueError(
                "ProfileEncodingTrainer requires FP32 trainable parameters; "
                f"found non-FP32 parameters: {non_fp32}"
            )

    def create_optimizer(self):
        """Create the optimizer only after validating its FP32 parameter set."""
        self._validate_trainable_parameter_dtypes()
        optimizer = super().create_optimizer()
        non_fp32 = [
            parameter.dtype
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.dtype is not torch.float32
        ]
        if non_fp32:
            raise ValueError("Profile optimizer contains non-FP32 parameters")
        return optimizer

    def _get_num_items_in_batch(self, batch_samples, device):
        """Count distributed targets without Accelerate's deprecated gather."""
        distributed_token_average = (
            self.args.average_tokens_across_devices
            and self.args.world_size > 1
        )
        if not distributed_token_average:
            return super()._get_num_items_in_batch(batch_samples, device)

        should_count = (
            len(batch_samples) > 0
            and "labels" in batch_samples[0]
            and (
                self.model_accepts_loss_kwargs
                or self.compute_loss_func is not None
            )
        )
        if not should_count:
            return None

        try:
            labels_for_count = [
                batch["shift_labels"]
                if "shift_labels" in batch
                else batch["labels"][..., 1:]
                if self._loss_shifts_labels
                else batch["labels"]
                for batch in batch_samples
            ]
            num_items_in_batch = sum(
                labels.ne(-100).sum() for labels in labels_for_count
            )
        except (TypeError, AttributeError):
            return None

        num_items_in_batch = self.accelerator.reduce(
            num_items_in_batch.to(device),
            reduction="sum",
        ).to(device)
        if self.args.n_gpu > 1 and num_items_in_batch.dim() == 0:
            num_items_in_batch = num_items_in_batch.unsqueeze(0).expand(
                self.args.n_gpu,
                -1,
            )
        if parallelism_config := getattr(
            self.accelerator,
            "parallelism_config",
            None,
        ):
            num_items_in_batch = (
                num_items_in_batch
                // parallelism_config.non_data_parallel_size
            )
        return num_items_in_batch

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
        profile_token_roles = model_inputs.pop("profile_token_roles", None)
        profile_field_ids = model_inputs.pop("profile_field_ids", None)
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
                    profile_token_roles=profile_token_roles,
                    profile_field_ids=profile_field_ids,
                    attention_mask=attention_mask,
                ),
            )
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        self._reporting_strategy.flush(trainer=self, logs=logs)
        super().log(logs, start_time)
