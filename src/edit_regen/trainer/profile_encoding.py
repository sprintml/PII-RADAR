"""Trainer for profile representation encoding models."""

from pathlib import Path

import torch

from transformers import Trainer
from transformers.trainer import TRAINING_ARGS_NAME

from src.edit_regen.data.contracts import PROFILE_KEYS, resolve_profile_keys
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

    _requires_loss_outputs = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._validate_trainable_parameter_dtypes()
        # The reconstruction target closes with EOS and then holds PAD, so both
        # suffixes are reported apart from the profile content tokens.
        tokenizer = getattr(self, "processing_class", None)
        self._eos_token_id = getattr(tokenizer, "eos_token_id", None)
        self._pad_token_id = getattr(tokenizer, "pad_token_id", None)
        # Per-field metrics are named by the vocabulary the configured cache was
        # built against, so a run over a different profile corpus reports that
        # corpus's fields instead of silently mislabelling them.
        self._profile_field_names = resolve_profile_keys(self.train_dataset)
        self._reporting_strategy: ReportingStrategy[ProfileReportBatch] = (
            ProfileReportingStrategy(
                eos_token_id=self._eos_token_id,
                pad_token_id=self._pad_token_id,
                field_names=self.profile_field_names,
            )
        )

    @property
    def profile_field_names(self) -> tuple[str, ...]:
        """Field vocabulary that per-field metrics are named by.

        Resolved from the configured dataset in ``__init__``. Adapter-contract
        test doubles replace that constructor, so fall back to the Privasis
        vocabulary rather than requiring the attribute to exist.
        """
        return getattr(self, "_profile_field_names", None) or tuple(PROFILE_KEYS)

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
        """Create explicit encoder/projector/canvas/LoRA AdamW groups."""
        self._validate_trainable_parameter_dtypes()
        if self.optimizer is not None:
            return self.optimizer
        if not all(hasattr(self.model, name) for name in ("encoder", "projector")):
            # Keep the trainer usable for small adapter-contract test doubles and
            # non-profile subclasses while production profile stacks use the
            # explicit campaign groups below.
            return super().create_optimizer()
        grouped: dict[str, list[torch.nn.Parameter]] = {
            "encoder": [],
            "qformer": [],
            "posterior": [],
            "projector_canvas": [],
            "decoder_lora": [],
        }
        unclassified = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("encoder.qformer."):
                grouped["qformer"].append(parameter)
            elif name.startswith("encoder."):
                grouped["encoder"].append(parameter)
            elif name.startswith("posterior."):
                grouped["posterior"].append(parameter)
            elif name.startswith("projector.") or name == "canvas_embedding":
                grouped["projector_canvas"].append(parameter)
            elif name.startswith("decoder.") and (
                name.endswith(".lora_A") or name.endswith(".lora_B")
            ):
                grouped["decoder_lora"].append(parameter)
            else:
                unclassified.append(name)
        if unclassified:
            raise ValueError(
                f"Unclassified profile optimizer parameters: {unclassified}"
            )
        if not grouped["encoder"] or not grouped["projector_canvas"]:
            raise ValueError("Profile optimizer requires encoder/projector parameters")

        encoder_lr = (
            self.args.encoder_learning_rate
            if self.args.encoder_learning_rate is not None
            else self.args.learning_rate
        )
        projector_lr = (
            self.args.projector_learning_rate
            if self.args.projector_learning_rate is not None
            else self.args.learning_rate
        )
        parameter_groups = [
            {
                "name": "encoder",
                "params": grouped["encoder"],
                "lr": float(encoder_lr),
                "weight_decay": float(self.args.encoder_weight_decay),
            },
        ]
        if grouped["qformer"]:
            qformer_lr = (
                self.args.qformer_learning_rate
                if self.args.qformer_learning_rate is not None
                else self.args.learning_rate
            )
            parameter_groups.append(
                {
                    "name": "qformer",
                    "params": grouped["qformer"],
                    "lr": float(qformer_lr),
                    "weight_decay": float(self.args.qformer_weight_decay),
                }
            )
        if grouped["posterior"]:
            parameter_groups.append(
                {
                    "name": "posterior",
                    "params": grouped["posterior"],
                    "lr": float(self.args.posterior_learning_rate),
                    "weight_decay": float(self.args.posterior_weight_decay),
                }
            )
        parameter_groups.append(
            {
                "name": "projector_canvas",
                "params": grouped["projector_canvas"],
                "lr": float(projector_lr),
                "weight_decay": 0.0,
            }
        )
        if grouped["decoder_lora"]:
            parameter_groups.append(
                {
                    "name": "decoder_lora",
                    "params": grouped["decoder_lora"],
                    "lr": float(self.args.decoder_lora_learning_rate),
                    "weight_decay": float(self.args.decoder_lora_weight_decay),
                }
            )
        self.optimizer = torch.optim.AdamW(
            parameter_groups,
            betas=(float(self.args.adam_beta1), float(self.args.adam_beta2)),
            eps=float(self.args.adam_epsilon),
        )
        optimizer = self.optimizer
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

    def _augment_loss(self, model, inputs, loss, outputs):
        """Allow auxiliary objectives to run before the reporting projection."""
        del model, inputs
        return loss, outputs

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
        needs_outputs = (
            return_outputs or should_capture or self._requires_loss_outputs
        )

        result = super().compute_loss(
            model,
            model_inputs,
            return_outputs=needs_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        if needs_outputs:
            loss, outputs = result
        else:
            return result
        loss, outputs = self._augment_loss(model, inputs, loss, outputs)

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
