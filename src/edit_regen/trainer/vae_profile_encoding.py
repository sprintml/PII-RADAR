"""Trainer for variational profile reconstruction, and the KL schedule it shares."""

from __future__ import annotations

import math

from torch import Tensor

from .profile_encoding import ProfileEncodingTrainer
from .reporting import VAEProfileReportingStrategy


def kl_beta_for_step(
    global_step: int,
    total_steps: int,
    warmup_ratio: float,
    beta_max: float = 0.001,
) -> float:
    """Linearly ramp beta from zero to beta_max over the initial updates."""
    if isinstance(global_step, bool) or int(global_step) < 0:
        raise ValueError("global_step must be a non-negative integer")
    if isinstance(total_steps, bool) or int(total_steps) <= 0:
        raise ValueError("total_steps must be a positive integer")
    ratio = float(warmup_ratio)
    if not math.isfinite(ratio) or not 0.0 < ratio <= 1.0:
        raise ValueError("warmup_ratio must be finite and in (0, 1]")
    beta_max = float(beta_max)
    if not math.isfinite(beta_max) or beta_max < 0.0:
        raise ValueError("beta_max must be finite and non-negative")
    warmup_updates = max(1, math.ceil(int(total_steps) * ratio))
    if warmup_updates == 1:
        return beta_max
    return min(float(int(global_step)) / (warmup_updates - 1), 1.0) * beta_max


def total_training_steps(state, args) -> int:
    """The optimizer-step horizon Trainer resolved for this run."""
    state_steps = int(getattr(state, "max_steps", 0) or 0)
    if state_steps > 0:
        return state_steps
    argument_steps = int(getattr(args, "max_steps", 0) or 0)
    if argument_steps > 0:
        return argument_steps
    raise RuntimeError(
        "VAE KL warmup requires Trainer to resolve the total optimizer steps"
    )


class VAEProfileEncodingTrainer(ProfileEncodingTrainer):
    """Apply a resumable KL warmup and report ELBO components."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The VAE objective is a mean over profiles, not a token-normalized
        # causal-LM loss.  Do not let Trainer apply token-count rescaling.
        self.model_accepts_loss_kwargs = False
        adapter = self._adapter_model()
        if not getattr(adapter, "variational_enabled", False):
            raise ValueError(
                "VAEProfileEncodingTrainer requires a variational profile model"
            )
        self._reporting_strategy = VAEProfileReportingStrategy(
            eos_token_id=self._eos_token_id,
            pad_token_id=self._pad_token_id,
            field_names=self.profile_field_names,
        )

    def _active_beta(self, model) -> float:
        if not model.training:
            return self.args.vae_kl_beta_max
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
        model_inputs["kl_beta"] = self._active_beta(model)
        labels = inputs.get("labels")
        if not isinstance(labels, Tensor) or labels.ndim == 0:
            raise ValueError("VAE training requires batched labels")
        return super().compute_loss(
            model,
            model_inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


__all__ = ["VAEProfileEncodingTrainer", "kl_beta_for_step", "total_training_steps"]
