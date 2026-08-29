"""Profile reconstruction trainer with fixed empirical latent noise."""

from src.edit_regen.models.fixed_noise import fixed_noise_scale_for_step

from .profile_encoding import ProfileEncodingTrainer


class FixedNoiseProfileEncodingTrainer(ProfileEncodingTrainer):
    """Ramp fixed latent noise according to the resumable optimizer step."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        model = self._adapter_model()
        if not getattr(model, "fixed_noise_enabled", False):
            raise ValueError("The model has not been configured for fixed noise")
        if model.canvas_embedding.requires_grad:
            raise ValueError("Fixed-noise continuation requires a frozen canvas")

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        adapter = self._adapter_model(model)
        scale = fixed_noise_scale_for_step(
            self.state.global_step,
            target_scale=adapter.fixed_noise_target_scale,
            ramp_steps=adapter.fixed_noise_ramp_steps,
        )
        adapter.set_fixed_noise_scale(scale)
        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )

    def log(self, logs, start_time=None):
        adapter = self._adapter_model()
        logs["fixed_noise_scale"] = adapter.fixed_noise_active_scale
        logs["fixed_noise_target_scale"] = adapter.fixed_noise_target_scale
        super().log(logs, start_time)


__all__ = ["FixedNoiseProfileEncodingTrainer"]
