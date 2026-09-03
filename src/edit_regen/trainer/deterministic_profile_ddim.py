"""Trainer for the posterior-free profile DDIM (no text-decode monitor yet)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from src.edit_regen.models.checkpoints import sha256_file

from .vae_profile_ddim import VAEProfileDDIMTrainer


class DeterministicProfileDDIMTrainer(VAEProfileDDIMTrainer):
    """Optimize only the FP32 conditional denoiser over a frozen deterministic encoder."""

    _ADAPTER_CLASS_NAME = "DeterministicProfileDDIM"

    @torch.no_grad()
    def _run_rank_zero_monitor(self, optimizer_step: int) -> None:
        raise NotImplementedError(
            "Deterministic profile DDIM does not yet support the wandb "
            "text-decode monitor; run this preset with a trainer.report_to "
            "that does not include 'wandb'."
        )

    def finalize_training_artifacts(self, checkpoint_path: str | Path) -> Path:
        """Atomically write the final source-bound DDIM training summary."""
        import json

        adapter = self._adapter_model()
        checkpoint_path = Path(checkpoint_path)
        resolved_path = Path(self.args.output_dir) / "resolved_config.yaml"
        resolved: Any = None
        if resolved_path.is_file():
            import yaml

            with resolved_path.open("r", encoding="utf-8") as handle:
                resolved = yaml.safe_load(handle)
        final_metrics: dict[str, Any] = {}
        for record in self.state.log_history:
            for name, value in record.items():
                if isinstance(value, (bool, int, float)):
                    final_metrics[name] = value
        trainable_parameters = sum(
            parameter.numel()
            for parameter in adapter.parameters()
            if parameter.requires_grad
        )
        payload = {
            "source_bindings": {
                "deterministic_checkpoint": adapter.source_checkpoint_path,
                "deterministic_checkpoint_sha256": adapter.source_checkpoint_sha256,
                "encoder_sha256": adapter.source_component_hashes["encoder"],
            },
            "resolved_configuration": resolved,
            "final_metrics": final_metrics,
            "latest_validation_diagnostics": self._latest_validation,
            "ddim_parameter_count": trainable_parameters,
            "final_checkpoint": str(checkpoint_path.resolve()),
            "final_checkpoint_sha256": sha256_file(checkpoint_path),
        }
        destination = Path(self.args.output_dir) / "ddim_training_summary.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, destination)
        return destination


__all__ = ["DeterministicProfileDDIMTrainer"]
