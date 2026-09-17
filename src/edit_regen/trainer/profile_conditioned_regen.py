"""Trainer for the profile-conditioned ReGen extension."""

import json
from pathlib import Path

import torch
from transformers.trainer import TRAINING_ARGS_NAME

from src.edit_regen.models.checkpoints import (
    load_model_checkpoint,
    save_model_checkpoint,
)

from .regen import ReGenTrainer
from .replacement_callbacks import replacement_metadata


class ProfileConditionedReGenTrainer(ReGenTrainer):
    """ReGen loss/reporting with explicit profile-component optimizer groups."""

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        result = super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        loss = result[0] if isinstance(result, tuple) else result
        # A CTC alignment can go infinite on a capacity edge, and a silent NaN
        # would poison every remaining step of a one-epoch run.
        if not torch.isfinite(loss).all():
            raise FloatingPointError(
                "Nonfinite replacement loss; stop this run and investigate"
            )
        return result

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        grouped: dict[str, list[torch.nn.Parameter]] = {
            "encoder": [],
            "posterior": [],
            "projector": [],
            "decoder_lora": [],
            "full_decoder": [],
            "copy_gate": [],
            "frame_expand": [],
        }
        unclassified = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("encoder."):
                grouped["encoder"].append(parameter)
            elif name.startswith("posterior."):
                grouped["posterior"].append(parameter)
            elif name.startswith("projector."):
                grouped["projector"].append(parameter)
            elif name.startswith("copy_gate."):
                grouped["copy_gate"].append(parameter)
            elif name.startswith("frame_expand."):
                grouped["frame_expand"].append(parameter)
            elif name.endswith(".lora_A") or name.endswith(".lora_B"):
                grouped["decoder_lora"].append(parameter)
            elif name.startswith("model.") or name.startswith("lm_head."):
                grouped["full_decoder"].append(parameter)
            else:
                unclassified.append(name)
        if unclassified:
            raise ValueError(f"Unclassified conditioned parameters: {unclassified}")

        specs = {
            "encoder": (
                self.args.encoder_learning_rate or self.args.learning_rate,
                self.args.encoder_weight_decay,
            ),
            "posterior": (
                self.args.posterior_learning_rate,
                self.args.posterior_weight_decay,
            ),
            "projector": (
                self.args.projector_learning_rate or self.args.learning_rate,
                0.0,
            ),
            "decoder_lora": (
                self.args.decoder_lora_learning_rate,
                self.args.decoder_lora_weight_decay,
            ),
            "full_decoder": (
                self.args.full_decoder_learning_rate or self.args.learning_rate,
                self.args.full_decoder_weight_decay,
            ),
            "copy_gate": (
                self.args.copy_gate_learning_rate or self.args.learning_rate,
                self.args.copy_gate_weight_decay,
            ),
            # The CTC frame expansion starts at stacked identities, so it is a
            # head that has to move, not a warm-started one: its own group keeps
            # it off the gate's schedule and away from the decoder's weight decay,
            # which would pull those identities back towards zero.
            "frame_expand": (
                self.args.frame_expand_learning_rate or self.args.learning_rate,
                self.args.frame_expand_weight_decay,
            ),
        }
        parameter_groups = [
            {
                "name": name,
                "params": parameters,
                "lr": float(specs[name][0]),
                "weight_decay": float(specs[name][1]),
            }
            for name, parameters in grouped.items()
            if parameters
        ]
        if not parameter_groups:
            raise ValueError("Conditioned ReGen has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            parameter_groups,
            betas=(float(self.args.adam_beta1), float(self.args.adam_beta2)),
            eps=float(self.args.adam_epsilon),
        )
        return self.optimizer

    def _adapter_model(self, model=None):
        wrapped = self.model if model is None else model
        unwrapped = self.accelerator.unwrap_model(wrapped, keep_torch_compile=False)
        if not callable(getattr(unwrapped, "checkpoint_state_dict", None)):
            raise TypeError("Conditioned model has no checkpoint_state_dict()")
        return unwrapped

    def _save(self, output_dir=None, state_dict=None):
        del state_dict
        output_path = Path(output_dir or self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        save_model_checkpoint(self._adapter_model(), output_path)
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_path)
        torch.save(self.args, output_path / TRAINING_ARGS_NAME)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        load_model_checkpoint(self._adapter_model(model), resume_from_checkpoint)

    def _load_best_model(self):
        if self.state.best_model_checkpoint is not None:
            self._load_from_checkpoint(
                self.state.best_model_checkpoint,
                model=self.model_wrapped,
            )

    def finalize_training_artifacts(self, checkpoint_path) -> Path:
        """Write the objective sidecar beside the run's final checkpoint.

        The validation snapshot gets one from ``_PeriodicValidationCallback``,
        and evaluation reads it to refuse decoding a checkpoint under a
        different objective or upsample factor than it was trained under. The
        final checkpoint is the one the benchmarks score, so it carries the
        same sidecar instead of falling through that check unchecked.
        """
        sidecar = Path(checkpoint_path).parent / "replacement_objective.json"
        sidecar.write_text(
            json.dumps(replacement_metadata(self._adapter_model()), indent=2)
        )
        return sidecar
