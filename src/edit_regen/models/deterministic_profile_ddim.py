"""Conditional DDIM over a frozen deterministic profile-encoder embedding."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn
from transformers import PretrainedConfig

from src.edit_regen.config import ProfileDDIMConfig, ProfileEncoderConfig, ProfileQFormerConfig

from .checkpoints import (
    resolve_model_checkpoint,
    sha256_file,
    validate_component_hashes,
)
from .profile_encoder import ModernBERTwQFormer, ModernBertProfileEncoder
from .vae_profile_ddim import (
    ConditionalVelocityMLP,
    VAEProfileDDIMOutput,
    assert_frozen,
    cosine_beta_schedule,
    run_ddim_sample,
    run_diffusion_loss,
)


def _deterministic_source_payload(checkpoint_path: str | Path) -> tuple[Path, dict, dict]:
    path = resolve_model_checkpoint(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Source checkpoint {path} must contain a mapping")
    metadata = payload.get("metadata")
    state_dict = payload.get("state_dict")
    if not isinstance(metadata, Mapping) or not isinstance(state_dict, dict):
        raise ValueError("Source checkpoint must use the adapter checkpoint envelope")
    if metadata.get("checkpoint_type") != (
        "profile_encoder_decoder_adapter"
    ) or metadata.get("format_version") not in {4, 5}:
        raise ValueError(
            "Source checkpoint is not a supported deterministic profile "
            "reconstruction checkpoint"
        )
    if metadata.get("encoder_kind") not in {"modernbert", "modernbert_qformer"}:
        raise ValueError("Deterministic profile DDIM requires a ModernBERT encoder")
    return path, dict(metadata), state_dict


class DeterministicProfileDDIM(nn.Module):
    """Learn a layout-conditional prior over a frozen deterministic embedding."""

    main_input_name = "encoder_input_ids"

    def __init__(
        self,
        encoder: nn.Module,
        ddim_config: ProfileDDIMConfig,
        *,
        source_checkpoint_path: str | Path,
        source_checkpoint_sha256: str,
        source_component_hashes: Mapping[str, str],
        source_metadata: Mapping[str, object],
    ) -> None:
        super().__init__()
        ddim_config.validate()
        if int(getattr(encoder, "output_dim", -1)) != ddim_config.latent_dim:
            raise ValueError("encoder output width must match DDIM latent_dim")
        if int(getattr(encoder, "output_slots", -1)) != ddim_config.latent_slots:
            raise ValueError("encoder output slots must match DDIM latent_slots")
        self.encoder = encoder.float()
        self.denoiser = ConditionalVelocityMLP(ddim_config)
        self.ddim_config = ddim_config
        self.config = PretrainedConfig()
        self.config.use_cache = False
        self.source_checkpoint_path = str(Path(source_checkpoint_path).resolve())
        self.source_checkpoint_sha256 = str(source_checkpoint_sha256)
        self.source_component_hashes = dict(source_component_hashes)
        self.source_metadata = dict(source_metadata)

        betas = cosine_beta_schedule(ddim_config.diffusion_steps)
        alpha_bars = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("betas", betas, persistent=False)
        self.register_buffer("alpha_bars", alpha_bars, persistent=False)
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    @classmethod
    def from_deterministic_checkpoint(
        cls,
        *,
        encoder_model: nn.Module,
        encoder_config: ProfileEncoderConfig,
        ddim_config: ProfileDDIMConfig,
        checkpoint_path: str | Path,
    ) -> "DeterministicProfileDDIM":
        """Restore exactly encoder tensors from a trained deterministic checkpoint."""
        path, metadata, source_state = _deterministic_source_payload(checkpoint_path)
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
            raise ValueError(f"Source encoder identity mismatch: {mismatches}")
        encoder_topology = metadata.get("encoder_topology")
        if not isinstance(encoder_topology, Mapping):
            raise ValueError("Source checkpoint has no encoder topology")
        source_slots = int(encoder_topology.get("output_slots", 1))
        if source_slots != ddim_config.latent_slots:
            raise ValueError(
                "Source encoder slot count does not match DDIM latent_slots"
            )
        if metadata.get("encoder_kind") == "modernbert_qformer":
            topology = metadata.get("qformer_topology")
            if not isinstance(topology, Mapping):
                raise ValueError("Source Q-Former checkpoint has no Q-Former topology")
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
        hashes = validate_component_hashes(metadata, source_state, ("encoder",))
        model = cls(
            encoder,
            ddim_config,
            source_checkpoint_path=path,
            source_checkpoint_sha256=sha256_file(path),
            source_component_hashes=hashes,
            source_metadata=metadata,
        )
        transfer = {
            name: value
            for name, value in source_state.items()
            if name.startswith("encoder.")
        }
        expected = {
            name for name in model.state_dict() if name.startswith("encoder.")
        }
        if set(transfer) != expected:
            raise ValueError(
                "Source encoder keys do not match; "
                f"missing={sorted(expected - set(transfer))}, "
                f"unexpected={sorted(set(transfer) - expected)}"
            )
        incompatible = model.load_state_dict(transfer, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(
                f"Selective encoder restore produced {incompatible.unexpected_keys}"
            )
        model.assert_frozen_source()
        return model

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def assert_frozen_source(self) -> None:
        """Prove the source target network remains immutable and in eval mode."""
        assert_frozen((("encoder", self.encoder),))

    @torch.no_grad()
    def encode_target(
        self, encoder_input_ids: Tensor, encoder_attention_mask: Tensor | None = None
    ) -> Tensor:
        """Return the exact detached encoder embedding used as the DDIM target."""
        self.assert_frozen_source()
        encoded = self.encoder(encoder_input_ids, encoder_attention_mask).float()
        if encoded.requires_grad or encoded.grad_fn is not None:
            raise RuntimeError("Deterministic targets must be detached")
        return encoded.detach()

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
            "checkpoint_type": "deterministic_profile_ddim",
            "format_version": 1,
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "source_encoder_sha256": self.source_component_hashes["encoder"],
            "source_checkpoint": self.source_checkpoint_path,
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


__all__ = ["DeterministicProfileDDIM"]
