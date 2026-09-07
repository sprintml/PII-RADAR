"""Conditional DDIM over frozen variational profile-posterior means."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import PretrainedConfig
from transformers.utils import ModelOutput

from src.edit_regen.config import (
    ProfileDDIMConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileQFormerConfig,
    ProfileVAEConfig,
)

from .checkpoints import (
    resolve_model_checkpoint,
    sha256_file,
    state_dict_sha256,
    validate_component_hashes,
)
from .lora import inject_qwen_attention_lora
from .profile_encoder import (
    GaussianProfileLatent,
    ModernBERTwQFormer,
    ModernBertProfileEncoder,
)
from .profile_projector import ProfileProjector


@dataclass
class VAEProfileDDIMOutput(ModelOutput):
    """Loss plus the detached values used by distributed reporting."""

    loss: Tensor | None = None
    per_example_loss: Tensor | None = None
    timesteps: Tensor | None = None
    snr: Tensor | None = None
    target_velocity: Tensor | None = None
    predicted_velocity: Tensor | None = None
    noisy_latent: Tensor | None = None
    posterior_mean: Tensor | None = None


class FiLMResidualBlock(nn.Module):
    """Pre-normalized residual MLP block modulated by time and layout."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, dtype=torch.float32)
        self.film = nn.Linear(width, 2 * width, dtype=torch.float32)
        self.input_projection = nn.Linear(width, width, dtype=torch.float32)
        self.output_projection = nn.Linear(width, width, dtype=torch.float32)

    def forward(self, hidden: Tensor, context: Tensor) -> Tensor:
        scale, shift = self.film(context).chunk(2, dim=-1)
        values = self.norm(hidden)
        values = values * (1.0 + scale) + shift
        values = self.input_projection(values)
        values = F.silu(values)
        return hidden + self.output_projection(values)


def sinusoidal_timestep_embedding(timesteps: Tensor, dimension: int) -> Tensor:
    """Return standard sinusoidal timestep features in FP32."""
    if timesteps.ndim != 1:
        raise ValueError("timesteps must be a one-dimensional tensor")
    if dimension <= 0 or dimension % 2:
        raise ValueError("timestep embedding dimension must be positive and even")
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    return torch.cat((angles.sin(), angles.cos()), dim=1)


def cosine_beta_schedule(steps: int, offset: float = 0.008) -> Tensor:
    """Nichol-Dhariwal cosine schedule with a finite final beta."""
    if isinstance(steps, bool) or int(steps) <= 1:
        raise ValueError("diffusion steps must be greater than one")
    points = torch.linspace(0, int(steps), int(steps) + 1, dtype=torch.float64)
    alpha_bar = torch.cos(
        ((points / int(steps)) + float(offset))
        / (1.0 + float(offset))
        * math.pi
        / 2.0
    ).square()
    alpha_bar = alpha_bar / alpha_bar[0]
    return (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(
        min=1.0e-8, max=0.999
    ).float()


class ConditionalVelocityMLP(nn.Module):
    """Eight-block FP32 FiLM residual MLP used for velocity prediction."""

    def __init__(self, config: ProfileDDIMConfig) -> None:
        super().__init__()
        self.config = config
        self.latent_projection = nn.Linear(
            config.latent_dim, config.model_width, dtype=torch.float32
        )
        self.time_projection = nn.Sequential(
            nn.Linear(
                config.timestep_embedding_dim,
                config.model_width,
                dtype=torch.float32,
            ),
            nn.SiLU(),
            nn.Linear(config.model_width, config.model_width, dtype=torch.float32),
        )
        self.layout_projection = nn.Sequential(
            nn.Linear(config.layout_fields + 1, config.model_width, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(config.model_width, config.model_width, dtype=torch.float32),
        )
        self.blocks = nn.ModuleList(
            FiLMResidualBlock(config.model_width) for _ in range(config.depth)
        )
        if config.latent_slots > 1:
            self.slot_embeddings = nn.Parameter(
                torch.empty(
                    config.latent_slots, config.model_width, dtype=torch.float32
                )
            )
            nn.init.normal_(self.slot_embeddings, mean=0.0, std=0.02)
            self.slot_norms = nn.ModuleList(
                nn.LayerNorm(config.model_width, dtype=torch.float32)
                for _ in range(config.depth)
            )
            self.slot_mixers = nn.ModuleList(
                nn.MultiheadAttention(
                    config.model_width,
                    1,
                    dropout=0.0,
                    batch_first=True,
                    dtype=torch.float32,
                )
                for _ in range(config.depth)
            )
        else:
            self.register_parameter("slot_embeddings", None)
            self.slot_norms = nn.ModuleList()
            self.slot_mixers = nn.ModuleList()
        self.output_norm = nn.LayerNorm(config.model_width, dtype=torch.float32)
        self.output_projection = nn.Linear(
            config.model_width, config.latent_dim, dtype=torch.float32
        )

    def _layout_features(
        self, value_token_counts: Tensor, total_lengths: Tensor
    ) -> Tensor:
        if value_token_counts.ndim != 2 or value_token_counts.shape[1] != (
            self.config.layout_fields
        ):
            raise ValueError(
                "layout_value_token_counts must be shaped [batch, layout_fields]"
            )
        if total_lengths.ndim != 1 or total_lengths.shape[0] != (
            value_token_counts.shape[0]
        ):
            raise ValueError("qwen_total_lengths must contain one value per row")
        if (value_token_counts < 0).any() or (total_lengths <= 0).any():
            raise ValueError("layout counts must be non-negative and lengths positive")
        values = torch.cat(
            (value_token_counts.float(), total_lengths.float().unsqueeze(1)), dim=1
        )
        # Log-count features retain exact zero/missing-field information while
        # keeping unusually long tokenizations numerically tame.
        return torch.log1p(values)

    def forward(
        self,
        noisy_latent: Tensor,
        timesteps: Tensor,
        layout_value_token_counts: Tensor,
        qwen_total_lengths: Tensor,
    ) -> Tensor:
        if noisy_latent.ndim != 3 or noisy_latent.shape[1:] != (
            self.config.latent_slots,
            self.config.latent_dim,
        ):
            raise ValueError("noisy_latent must be shaped [batch, slots, latent_dim]")
        if timesteps.shape != noisy_latent.shape[:1]:
            raise ValueError("timesteps must contain one value per profile")
        with torch.autocast(device_type=noisy_latent.device.type, enabled=False):
            time = sinusoidal_timestep_embedding(
                timesteps, self.config.timestep_embedding_dim
            )
            layout = self._layout_features(
                layout_value_token_counts, qwen_total_lengths
            )
            context = (
                self.time_projection(time) + self.layout_projection(layout)
            ).unsqueeze(1)
            hidden = self.latent_projection(noisy_latent.float())
            if self.slot_embeddings is not None:
                hidden = hidden + self.slot_embeddings.unsqueeze(0)
            for index, block in enumerate(self.blocks):
                hidden = block(hidden, context)
                if self.slot_embeddings is not None:
                    normalized = self.slot_norms[index](hidden)
                    mixed, _ = self.slot_mixers[index](
                        normalized, normalized, normalized, need_weights=False
                    )
                    hidden = hidden + mixed
            return self.output_projection(self.output_norm(hidden))


def _source_payload(checkpoint_path: str | Path) -> tuple[Path, dict, dict]:
    path = resolve_model_checkpoint(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Source VAE checkpoint {path} must contain a mapping")
    metadata = payload.get("metadata")
    state_dict = payload.get("state_dict")
    if not isinstance(metadata, Mapping) or not isinstance(state_dict, dict):
        raise ValueError("Source VAE must use the adapter checkpoint envelope")
    if metadata.get("checkpoint_type") != (
        "variational_profile_encoder_decoder_adapter"
    ) or metadata.get("format_version") not in {1, 2}:
        raise ValueError("Source checkpoint is not a supported trained profile VAE")
    if metadata.get("encoder_kind") not in {"modernbert", "modernbert_qformer"}:
        raise ValueError("Profile DDIM requires a ModernBERT VAE encoder")
    return path, dict(metadata), state_dict


def assert_frozen(named_modules: Sequence[tuple[str, nn.Module]]) -> None:
    """Prove every listed module remains immutable and in eval mode."""
    trainable = [
        name
        for module_name, module in named_modules
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    ]
    if trainable:
        raise RuntimeError(f"Frozen source exposes trainable parameters: {trainable}")
    if any(module.training for _, module in named_modules):
        raise RuntimeError("Frozen source modules must remain in eval mode")


def _schedule_values(values: Tensor, timesteps: Tensor) -> Tensor:
    selected = values.to(device=timesteps.device)[timesteps.long()]
    return selected.view(-1, 1, 1)


def run_diffusion_loss(
    denoiser: "ConditionalVelocityMLP",
    alpha_bars: Tensor,
    ddim_config: ProfileDDIMConfig,
    target: Tensor,
    layout_value_token_counts: Tensor,
    qwen_total_lengths: Tensor,
    *,
    timesteps: Tensor | None = None,
    noise: Tensor | None = None,
) -> "VAEProfileDDIMOutput":
    """Apply cosine forward diffusion and the v-prediction MSE objective."""
    if target.ndim != 3 or target.shape[1:] != (
        ddim_config.latent_slots,
        ddim_config.latent_dim,
    ):
        raise ValueError("target must be shaped [batch, slots, latent_dim]")
    batch_size = target.shape[0]
    device = target.device
    if timesteps is None:
        timesteps = torch.randint(
            ddim_config.diffusion_steps, (batch_size,), device=device
        )
    else:
        timesteps = timesteps.to(device=device, dtype=torch.long)
    if timesteps.shape != (batch_size,) or (
        (timesteps < 0).any() or (timesteps >= ddim_config.diffusion_steps).any()
    ):
        raise ValueError("timesteps are outside the configured schedule")
    noise = (
        torch.randn_like(target, dtype=torch.float32)
        if noise is None
        else noise.to(device=device, dtype=torch.float32)
    )
    if noise.shape != target.shape or not torch.isfinite(noise).all():
        raise ValueError("noise must be finite and match target")
    with torch.autocast(device_type=device.type, enabled=False):
        target = target.float()
        alpha_bar = _schedule_values(alpha_bars, timesteps)
        sqrt_alpha = alpha_bar.sqrt()
        sqrt_one_minus_alpha = (1.0 - alpha_bar).sqrt()
        noisy = sqrt_alpha * target + sqrt_one_minus_alpha * noise
        velocity = sqrt_alpha * noise - sqrt_one_minus_alpha * target
        predicted = denoiser(
            noisy,
            timesteps,
            layout_value_token_counts,
            qwen_total_lengths,
        )
        per_example = (predicted - velocity).square().mean(dim=(1, 2))
        snr = (alpha_bar / (1.0 - alpha_bar).clamp_min(1.0e-12)).flatten()
    return VAEProfileDDIMOutput(
        loss=per_example.mean(),
        per_example_loss=per_example,
        timesteps=timesteps,
        snr=snr,
        target_velocity=velocity,
        predicted_velocity=predicted,
        noisy_latent=noisy,
        posterior_mean=target,
    )


@torch.no_grad()
def run_ddim_sample(
    denoiser: "ConditionalVelocityMLP",
    alpha_bars: Tensor,
    ddim_config: ProfileDDIMConfig,
    layout_value_token_counts: Tensor,
    qwen_total_lengths: Tensor,
    *,
    initial_noise: Tensor | None = None,
    generator: torch.Generator | None = None,
    sampling_steps: int | None = None,
) -> Tensor:
    """Draw deterministic eta-zero DDIM latents for the supplied layouts."""
    batch_size = layout_value_token_counts.shape[0]
    device = layout_value_token_counts.device
    steps = int(sampling_steps or ddim_config.ddim_sampling_steps)
    if steps <= 0 or steps > ddim_config.diffusion_steps:
        raise ValueError("sampling_steps are outside the diffusion schedule")
    if initial_noise is None:
        latent = torch.randn(
            batch_size,
            ddim_config.latent_slots,
            ddim_config.latent_dim,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
    else:
        latent = initial_noise.to(device=device, dtype=torch.float32).clone()
    if latent.shape != (
        batch_size,
        ddim_config.latent_slots,
        ddim_config.latent_dim,
    ):
        raise ValueError("initial_noise must be shaped [batch, slots, latent_dim]")
    schedule = torch.linspace(
        ddim_config.diffusion_steps - 1,
        0,
        steps,
        device=device,
        dtype=torch.float64,
    ).round().long()
    # Rounding cannot duplicate when steps <= diffusion_steps, but keeping
    # this assertion makes sampler identity explicit in checkpoints/tests.
    if schedule.unique().numel() != steps:
        raise RuntimeError("DDIM timestep selection contains duplicates")
    for index, timestep in enumerate(schedule):
        timesteps = timestep.expand(batch_size)
        alpha = alpha_bars[timestep].float()
        predicted_velocity = denoiser(
            latent,
            timesteps,
            layout_value_token_counts,
            qwen_total_lengths,
        )
        predicted_x0 = alpha.sqrt() * latent - (
            1.0 - alpha
        ).sqrt() * predicted_velocity
        predicted_noise = (1.0 - alpha).sqrt() * latent + alpha.sqrt() * (
            predicted_velocity
        )
        previous_alpha = (
            torch.ones((), device=device, dtype=torch.float32)
            if index + 1 == len(schedule)
            else alpha_bars[schedule[index + 1]].float()
        )
        latent = previous_alpha.sqrt() * predicted_x0 + (
            1.0 - previous_alpha
        ).sqrt() * predicted_noise
    return latent.float()


class VAEProfileDDIM(nn.Module):
    """Learn a layout-conditional prior over frozen VAE posterior means."""

    main_input_name = "encoder_input_ids"

    def __init__(
        self,
        encoder: nn.Module,
        posterior: nn.Module,
        ddim_config: ProfileDDIMConfig,
        *,
        source_vae_path: str | Path,
        source_vae_sha256: str,
        source_component_hashes: Mapping[str, str],
        source_metadata: Mapping[str, object],
    ) -> None:
        super().__init__()
        ddim_config.validate()
        if int(getattr(encoder, "output_dim", -1)) != ddim_config.latent_dim:
            raise ValueError("encoder output width must match DDIM latent_dim")
        if int(getattr(encoder, "output_slots", -1)) != ddim_config.latent_slots:
            raise ValueError("encoder output slots must match DDIM latent_slots")
        if int(getattr(posterior, "output_dim", -1)) != ddim_config.latent_dim:
            raise ValueError("posterior output width must match DDIM latent_dim")
        self.encoder = encoder.float()
        self.posterior = posterior.float()
        self.denoiser = ConditionalVelocityMLP(ddim_config)
        self.ddim_config = ddim_config
        self.config = PretrainedConfig()
        self.config.use_cache = False
        self.source_vae_path = str(Path(source_vae_path).resolve())
        self.source_vae_sha256 = str(source_vae_sha256)
        self.source_component_hashes = dict(source_component_hashes)
        self.source_metadata = dict(source_metadata)

        betas = cosine_beta_schedule(ddim_config.diffusion_steps)
        alpha_bars = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("betas", betas, persistent=False)
        self.register_buffer("alpha_bars", alpha_bars, persistent=False)
        self.encoder.requires_grad_(False)
        self.posterior.requires_grad_(False)
        self.encoder.eval()
        self.posterior.eval()

    @classmethod
    def from_vae_checkpoint(
        cls,
        *,
        encoder_model: nn.Module,
        encoder_config: ProfileEncoderConfig,
        ddim_config: ProfileDDIMConfig,
        checkpoint_path: str | Path,
    ) -> "VAEProfileDDIM":
        """Restore exactly encoder/posterior tensors from a trained VAE."""
        path, metadata, source_state = _source_payload(checkpoint_path)
        identity = {
            "encoder_repository": encoder_config.repository,
            "encoder_revision": encoder_config.revision,
        }
        mismatches = {
            key: (metadata.get(key), value)
            for key, value in identity.items()
            if metadata.get(key) != value
        }
        if mismatches:
            raise ValueError(f"Source VAE encoder identity mismatch: {mismatches}")
        posterior_topology = metadata.get("posterior_topology")
        if not isinstance(posterior_topology, Mapping):
            raise ValueError("Source VAE has no posterior topology")
        expected_posterior = {
            "input_dim": ddim_config.latent_dim,
            "output_dim": ddim_config.latent_dim,
            "activation": "SiLU",
            "mean_parameterization": "residual_delta",
            "scale_parameterization": "clamped_log_variance",
            "prior": "standard_normal",
        }
        posterior_mismatches = {
            key: (posterior_topology.get(key), expected)
            for key, expected in expected_posterior.items()
            if posterior_topology.get(key) != expected
        }
        if posterior_mismatches:
            raise ValueError(
                "Source posterior topology does not match profile DDIM: "
                f"{posterior_mismatches}"
            )
        vae_config = ProfileVAEConfig(
            intermediate_dim=int(posterior_topology["intermediate_dim"]),
            log_variance_init=float(posterior_topology["log_variance_init"]),
            min_log_variance=float(posterior_topology["min_log_variance"]),
            max_log_variance=float(posterior_topology["max_log_variance"]),
        )
        encoder_topology = metadata.get("encoder_topology")
        if not isinstance(encoder_topology, Mapping):
            raise ValueError("Source VAE has no encoder topology")
        source_slots = int(encoder_topology.get("output_slots", 1))
        if source_slots != ddim_config.latent_slots:
            raise ValueError("Source VAE slot count does not match DDIM latent_slots")
        posterior_slots = int(posterior_topology.get("slots", 1))
        if posterior_slots != source_slots:
            raise ValueError("Source VAE encoder and posterior slot counts differ")
        if metadata.get("encoder_kind") == "modernbert_qformer":
            topology = metadata.get("qformer_topology")
            if not isinstance(topology, Mapping):
                raise ValueError("Source Q-Former VAE has no Q-Former topology")
            qformer_config = ProfileQFormerConfig(
                num_query_tokens=int(topology["num_query_tokens"]),
                num_attention_heads=int(topology["num_attention_heads"]),
                intermediate_dim=int(topology["intermediate_dim"]),
                dropout=float(topology["dropout"]),
                layer_norm_eps=float(topology["layer_norm_eps"]),
            )
            source_encoder_config = ProfileEncoderConfig(
                **{
                    **encoder_config.__dict__,
                    "kind": "modernbert_qformer",
                    "pooling": "qformer",
                }
            )
            encoder = ModernBERTwQFormer(
                encoder_model, source_encoder_config, qformer_config
            )
        else:
            source_encoder_config = ProfileEncoderConfig(
                **{
                    **encoder_config.__dict__,
                    "kind": "modernbert",
                    "pooling": metadata.get("encoder_pooling", "mean"),
                }
            )
            encoder = ModernBertProfileEncoder(encoder_model, source_encoder_config)
        posterior = GaussianProfileLatent(ddim_config.latent_dim, vae_config)
        hashes = validate_component_hashes(
            metadata, source_state, ("encoder", "posterior")
        )
        model = cls(
            encoder,
            posterior,
            ddim_config,
            source_vae_path=path,
            source_vae_sha256=sha256_file(path),
            source_component_hashes=hashes,
            source_metadata=metadata,
        )
        transfer = {
            name: value
            for name, value in source_state.items()
            if name.startswith("encoder.") or name.startswith("posterior.")
        }
        expected = {
            name
            for name in model.state_dict()
            if name.startswith("encoder.") or name.startswith("posterior.")
        }
        if set(transfer) != expected:
            raise ValueError(
                "Source VAE encoder/posterior keys do not match; "
                f"missing={sorted(expected - set(transfer))}, "
                f"unexpected={sorted(set(transfer) - expected)}"
            )
        incompatible = model.load_state_dict(transfer, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(
                f"Selective VAE restore produced {incompatible.unexpected_keys}"
            )
        model.assert_frozen_source()
        return model

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        self.posterior.eval()
        return self

    def assert_frozen_source(self) -> None:
        """Prove the source target network remains immutable and in eval mode."""
        assert_frozen((("encoder", self.encoder), ("posterior", self.posterior)))

    @torch.no_grad()
    def encode_target(
        self, encoder_input_ids: Tensor, encoder_attention_mask: Tensor | None = None
    ) -> Tensor:
        """Return the exact detached posterior mean used as the DDIM target."""
        self.assert_frozen_source()
        encoded = self.encoder(encoder_input_ids, encoder_attention_mask)
        mean = self.posterior(encoded, sample=False).mean.float()
        if mean.requires_grad or mean.grad_fn is not None:
            raise RuntimeError("Posterior-mean targets must be detached")
        return mean.detach()

    def diffusion_loss(
        self,
        target: Tensor,
        layout_value_token_counts: Tensor,
        qwen_total_lengths: Tensor,
        *,
        timesteps: Tensor | None = None,
        noise: Tensor | None = None,
    ) -> VAEProfileDDIMOutput:
        """Apply cosine forward diffusion and the v-prediction MSE objective."""
        return run_diffusion_loss(
            self.denoiser,
            self.alpha_bars,
            self.ddim_config,
            target,
            layout_value_token_counts,
            qwen_total_lengths,
            timesteps=timesteps,
            noise=noise,
        )

    def forward(
        self,
        encoder_input_ids: Tensor,
        encoder_attention_mask: Tensor | None,
        layout_value_token_counts: Tensor,
        qwen_total_lengths: Tensor,
        **kwargs,
    ) -> VAEProfileDDIMOutput:
        kwargs.pop("return_dict", None)
        kwargs.pop("num_items_in_batch", None)
        kwargs.pop("source_indices", None)
        if kwargs:
            raise TypeError(f"Unexpected DDIM inputs: {sorted(kwargs)}")
        target = self.encode_target(encoder_input_ids, encoder_attention_mask)
        return self.diffusion_loss(
            target, layout_value_token_counts, qwen_total_lengths
        )

    @torch.no_grad()
    def sample(
        self,
        layout_value_token_counts: Tensor,
        qwen_total_lengths: Tensor,
        *,
        initial_noise: Tensor | None = None,
        generator: torch.Generator | None = None,
        sampling_steps: int | None = None,
    ) -> Tensor:
        """Draw deterministic eta-zero DDIM latents for the supplied layouts."""
        return run_ddim_sample(
            self.denoiser,
            self.alpha_bars,
            self.ddim_config,
            layout_value_token_counts,
            qwen_total_lengths,
            initial_noise=initial_noise,
            generator=generator,
            sampling_steps=sampling_steps,
        )

    def checkpoint_state_dict(self) -> dict[str, Tensor]:
        return {
            name: value
            for name, value in self.state_dict().items()
            if name.startswith("denoiser.")
        }

    def checkpoint_metadata(self) -> dict[str, object]:
        config = self.ddim_config
        return {
            "checkpoint_type": "vae_profile_ddim",
            "format_version": 2,
            "source_vae_sha256": self.source_vae_sha256,
            "source_encoder_sha256": self.source_component_hashes["encoder"],
            "source_posterior_sha256": self.source_component_hashes["posterior"],
            "source_vae_checkpoint": self.source_vae_path,
            "encoder_repository": self.source_metadata.get("encoder_repository"),
            "encoder_revision": self.source_metadata.get("encoder_revision"),
            "latent_dim": config.latent_dim,
            "latent_slots": config.latent_slots,
            "topology": {
                "model_width": config.model_width,
                "depth": config.depth,
                "timestep_embedding_dim": config.timestep_embedding_dim,
                "layout_fields": config.layout_fields,
                "activation": "SiLU",
                "conditioning": "FiLM",
            },
            "diffusion": {
                "steps": config.diffusion_steps,
                "schedule": config.schedule,
                "prediction_type": config.prediction_type,
                "ddim_sampling_steps": config.ddim_sampling_steps,
                "eta": config.ddim_eta,
            },
        }


class ProfileMonitorDecodeOutput(NamedTuple):
    logits: Tensor
    prediction_mask: Tensor
    prefix_length: int

    @property
    def target_logits(self) -> Tensor:
        start = self.prefix_length - 1
        return self.logits[:, start : start + self.prediction_mask.shape[1]]


class VAEProfileMonitorDecoder(nn.Module):
    """Decoder-only source-VAE view, instantiated only by global rank zero."""

    def __init__(
        self,
        decoder: nn.Module,
        projector: ProfileProjector,
        canvas_embedding: Tensor,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.projector = projector
        self.canvas_embedding = nn.Parameter(canvas_embedding.float())
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def decode_prior(
        self, latent: Tensor, output_lengths: Tensor | Sequence[int]
    ) -> ProfileMonitorDecodeOutput:
        projected = self.projector(latent.float())
        lengths = torch.as_tensor(
            output_lengths, device=projected.device, dtype=torch.long
        )
        if lengths.ndim != 1 or lengths.shape[0] != projected.shape[0]:
            raise ValueError("output_lengths must contain one value per profile")
        maximum = int(lengths.max().item())
        positions = torch.arange(maximum, device=projected.device)
        prediction_mask = positions.unsqueeze(0) < lengths.unsqueeze(1)
        decoder_mask = torch.cat(
            (
                torch.ones(
                    projected.shape[0],
                    projected.shape[1],
                    device=projected.device,
                    dtype=torch.bool,
                ),
                prediction_mask,
            ),
            dim=1,
        )
        canvas = self.canvas_embedding.view(1, 1, -1).expand(
            projected.shape[0], maximum, -1
        )
        inputs = torch.cat((projected, canvas), dim=1).to(
            dtype=self.decoder.get_input_embeddings().weight.dtype
        )
        position_ids = decoder_mask.long().cumsum(dim=1) - 1
        position_ids.masked_fill_(~decoder_mask, 0)
        hidden = self.decoder.get_decoder()(
            inputs_embeds=inputs,
            attention_mask=decoder_mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        output = self.decoder.get_output_embeddings()
        logits = F.linear(hidden, output.weight, output.bias)
        return ProfileMonitorDecodeOutput(logits, prediction_mask, projected.shape[1])


def load_vae_monitor_decoder(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str,
    cache_dir: str | None = None,
) -> tuple[VAEProfileMonitorDecoder, object]:
    """Lazily construct the rank-zero Qwen/projector/canvas/LoRA view."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path, metadata, source_state = _source_payload(checkpoint_path)
    validate_component_hashes(
        metadata, source_state, ("projector", "canvas", "decoder_lora")
    )
    repository = str(metadata["base_model_name_or_path"])
    revision = str(metadata["qwen_revision"])
    device = torch.device(device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    shared = {"revision": revision, "cache_dir": cache_dir, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(
        repository, padding_side="left", use_fast=True, **shared
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    decoder = AutoModelForCausalLM.from_pretrained(
        repository,
        dtype=dtype,
        attn_implementation="sdpa",
        **shared,
    ).to(device)
    decoder.requires_grad_(False)
    decoder.config.is_causal = bool(metadata["decoder_is_causal"])
    decoder.config.use_cache = False
    for module in decoder.modules():
        if hasattr(module, "is_causal"):
            module.is_causal = bool(metadata["decoder_is_causal"])
    lora = metadata["lora_topology"]
    inject_qwen_attention_lora(
        decoder,
        rank=int(lora["rank"]),
        alpha=float(lora["alpha"]),
        dropout=float(lora["dropout"]),
        targets=tuple(lora["targets"]),
        expected_layers=int(lora["modules"]) // 4,
    )
    projector_topology = metadata["projector_topology"]
    projector = ProfileProjector(
        int(projector_topology["input_dim"]),
        decoder.get_input_embeddings(),
        ProfileProjectorConfig(
            intermediate_dim=int(projector_topology["intermediate_dim"])
        ),
    ).to(device)
    monitor = VAEProfileMonitorDecoder(
        decoder,
        projector,
        source_state["canvas_embedding"].to(device),
    ).to(device)
    selected = {
        name: value
        for name, value in source_state.items()
        if name.startswith("projector.")
        or name == "canvas_embedding"
        or (
            name.startswith("decoder.")
            and (name.endswith(".lora_A") or name.endswith(".lora_B"))
        )
    }
    expected = set(monitor.state_dict()) - {
        name
        for name in monitor.state_dict()
        if name.startswith("decoder.")
        and not (name.endswith(".lora_A") or name.endswith(".lora_B"))
    }
    if set(selected) != expected:
        raise ValueError(
            "Source VAE monitor components do not match decoder view; "
            f"missing={sorted(expected - set(selected))}, "
            f"unexpected={sorted(set(selected) - expected)}"
        )
    incompatible = monitor.load_state_dict(selected, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"Monitor restore produced {incompatible.unexpected_keys}")
    monitor.requires_grad_(False)
    monitor.eval()
    del source_state
    return monitor, tokenizer


__all__ = [
    "ConditionalVelocityMLP",
    "FiLMResidualBlock",
    "VAEProfileDDIM",
    "VAEProfileDDIMOutput",
    "VAEProfileMonitorDecoder",
    "assert_frozen",
    "cosine_beta_schedule",
    "load_vae_monitor_decoder",
    "run_ddim_sample",
    "run_diffusion_loss",
    "sinusoidal_timestep_embedding",
]
