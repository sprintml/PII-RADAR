"""Standalone bidirectional encoder for tokenized user profiles."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from src.edit_regen.config import (
    ProfileEncoderConfig,
    ProfileQFormerConfig,
    ProfileVAEConfig,
)

from .qformer import ProfileQFormer


class GaussianProfilePosterior(NamedTuple):
    """Parameters and selected state of a diagonal Gaussian posterior."""

    mean: Tensor
    log_variance: Tensor
    standard_deviation: Tensor
    latent: Tensor
    kl_per_profile: Tensor


class GaussianProfileLatent(nn.Module):
    """Project pooled profile states into a diagonal Gaussian posterior."""

    def __init__(self, input_dim: int, config: ProfileVAEConfig) -> None:
        super().__init__()
        if isinstance(input_dim, bool) or not isinstance(input_dim, int):
            raise TypeError("input_dim must be an integer")
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if not isinstance(config, ProfileVAEConfig):
            raise TypeError("config must be a ProfileVAEConfig")
        config.validate()

        self.input_dim = int(input_dim)
        self.output_dim = int(input_dim)
        self.config = config
        self.mean_projector = self._projector(config.intermediate_dim)
        self.log_variance_projector = self._projector(config.intermediate_dim)
        with torch.no_grad():
            self.mean_projector[-1].weight.zero_()
            self.mean_projector[-1].bias.zero_()
            self.log_variance_projector[-1].weight.zero_()
            self.log_variance_projector[-1].bias.fill_(
                config.log_variance_init
            )

    def _projector(self, intermediate_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(
                self.input_dim,
                intermediate_dim,
                dtype=torch.float32,
            ),
            nn.SiLU(),
            nn.Linear(
                intermediate_dim,
                self.output_dim,
                dtype=torch.float32,
            ),
        )

    def posterior_parameters(self, encoded_profiles: Tensor) -> tuple[Tensor, Tensor]:
        """Return FP32 posterior mean and clamped log-variance."""
        self._validate_encoded(encoded_profiles)
        with torch.autocast(
            device_type=encoded_profiles.device.type,
            enabled=False,
        ):
            encoded = encoded_profiles.float()
            mean = encoded + self.mean_projector(encoded)
            log_variance = self.log_variance_projector(encoded).clamp(
                self.config.min_log_variance,
                self.config.max_log_variance,
            )
        return mean, log_variance

    @staticmethod
    def kl_divergence(mean: Tensor, log_variance: Tensor) -> Tensor:
        """Return KL(q(z|x) || N(0,I)) summed over latent coordinates."""
        if mean.shape != log_variance.shape or mean.ndim != 3:
            raise ValueError(
                "mean and log_variance must be matching [batch, slots, latent] tensors"
            )
        with torch.autocast(device_type=mean.device.type, enabled=False):
            mean_fp32 = mean.float()
            log_variance_fp32 = log_variance.float()
            kl = 0.5 * (
                mean_fp32.square()
                + log_variance_fp32.exp()
                - 1.0
                - log_variance_fp32
            ).sum(dim=(-2, -1))
        return kl.clamp_min(0.0)

    @staticmethod
    def reparameterize(
        mean: Tensor,
        log_variance: Tensor,
        *,
        sample: bool,
        epsilon: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Select the posterior mean or draw one differentiable sample."""
        if mean.shape != log_variance.shape or mean.ndim != 3:
            raise ValueError(
                "mean and log_variance must be matching [batch, slots, latent] tensors"
            )
        if not isinstance(sample, bool):
            raise TypeError("sample must be a boolean")
        if epsilon is not None and epsilon.shape != mean.shape:
            raise ValueError("epsilon must match the posterior parameter shape")
        with torch.autocast(device_type=mean.device.type, enabled=False):
            mean_fp32 = mean.float()
            standard_deviation = torch.exp(0.5 * log_variance.float())
            if sample:
                noise = (
                    torch.randn_like(mean_fp32)
                    if epsilon is None
                    else epsilon.to(device=mean.device, dtype=torch.float32)
                )
                if not torch.isfinite(noise).all():
                    raise ValueError("epsilon must contain only finite values")
                latent = mean_fp32 + standard_deviation * noise
            else:
                latent = mean_fp32
        return latent, standard_deviation

    def forward(
        self,
        encoded_profiles: Tensor,
        *,
        sample: bool,
        epsilon: Tensor | None = None,
    ) -> GaussianProfilePosterior:
        mean, log_variance = self.posterior_parameters(encoded_profiles)
        latent, standard_deviation = self.reparameterize(
            mean,
            log_variance,
            sample=sample,
            epsilon=epsilon,
        )
        return GaussianProfilePosterior(
            mean=mean,
            log_variance=log_variance,
            standard_deviation=standard_deviation,
            latent=latent,
            kl_per_profile=self.kl_divergence(mean, log_variance),
        )

    def _validate_encoded(self, encoded_profiles: Tensor) -> None:
        if not isinstance(encoded_profiles, Tensor):
            raise TypeError("encoded_profiles must be a Tensor")
        if encoded_profiles.ndim != 3:
            raise ValueError(
                "encoded_profiles must be shaped [batch, slots, hidden]"
            )
        if encoded_profiles.shape[-1] != self.input_dim:
            raise ValueError(
                "encoded profile width must match the posterior input width"
            )


def _sinusoidal_positions(
    max_positions: int,
    hidden_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Build fixed sinusoidal positions shaped ``[max_positions, hidden]``."""
    positions = torch.arange(max_positions, device=device, dtype=torch.float32)
    frequencies = torch.exp(
        torch.arange(0, hidden_dim, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / hidden_dim)
    )
    angles = positions.unsqueeze(1) * frequencies.unsqueeze(0)
    encoding = torch.zeros(
        max_positions,
        hidden_dim,
        device=device,
        dtype=torch.float32,
    )
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles.cos()[:, : encoding[:, 1::2].shape[1]]
    return encoding.to(dtype=dtype)


class ProfileEncoder(nn.Module):
    """Encode a tokenized profile into one hidden-width profile slot."""

    is_causal = False
    kind = "scratch"

    def __init__(
        self,
        embedding_layer: nn.Embedding,
        config: ProfileEncoderConfig,
    ) -> None:
        super().__init__()
        if not isinstance(embedding_layer, nn.Embedding):
            raise TypeError("embedding_layer must be an nn.Embedding")
        if not isinstance(config, ProfileEncoderConfig):
            raise TypeError("config must be a ProfileEncoderConfig")
        config.validate()

        self.config = config
        self.embedding_layer = embedding_layer
        self.embedding_layer.requires_grad_(False)
        self.embedding_dim = int(embedding_layer.embedding_dim)
        self.output_dim = int(config.hidden_dim)
        self.output_slots = 1

        factory_kwargs = {
            "device": embedding_layer.weight.device,
            "dtype": torch.float32,
        }
        self.down_projection = nn.Linear(
            self.embedding_dim,
            config.hidden_dim,
            **factory_kwargs,
        )
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=config.hidden_dim,
                    nhead=config.num_attention_heads,
                    dim_feedforward=config.feedforward_dim,
                    dropout=config.dropout,
                    activation=config.activation,
                    layer_norm_eps=config.layer_norm_eps,
                    batch_first=True,
                    norm_first=config.norm_first,
                    **factory_kwargs,
                )
                for _ in range(config.depth)
            ]
        )
        self.final_norm = nn.LayerNorm(
            config.hidden_dim,
            eps=config.layer_norm_eps,
            **factory_kwargs,
        )
        self.register_buffer(
            "position_encoding",
            _sinusoidal_positions(
                config.max_position_embeddings,
                config.hidden_dim,
                **factory_kwargs,
            ),
            persistent=False,
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Return one mask-pooled slot shaped ``[batch, 1, hidden]``."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be shaped [batch, sequence]")
        batch_size, sequence_length = input_ids.shape
        if batch_size == 0 or sequence_length == 0:
            raise ValueError("input_ids must contain a non-empty batch and sequence")
        if sequence_length > self.config.max_position_embeddings:
            raise ValueError(
                "input sequence length exceeds max_position_embeddings: "
                f"{sequence_length} > {self.config.max_position_embeddings}"
            )

        if attention_mask is None:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "attention_mask and input_ids must have matching shapes"
                )
            if attention_mask.dtype != torch.bool and not torch.all(
                (attention_mask == 0) | (attention_mask == 1)
            ):
                raise ValueError("attention_mask values must be either zero or one")
            valid_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        if not valid_mask.any(dim=1).all():
            raise ValueError("each profile must contain at least one valid token")

        position_ids = valid_mask.long().cumsum(dim=1) - 1
        position_ids.masked_fill_(~valid_mask, 0)

        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            hidden_states = self.embedding_layer(input_ids).to(dtype=torch.float32)
            hidden_states = self.down_projection(hidden_states)
            hidden_states = hidden_states + self.position_encoding[position_ids]

            padding_mask = ~valid_mask
            for layer in self.layers:
                hidden_states = layer(
                    hidden_states,
                    src_key_padding_mask=padding_mask,
                    is_causal=False,
                )
            hidden_states = self.final_norm(hidden_states)

            pool_mask = valid_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
            pooled = (hidden_states * pool_mask).sum(dim=1) / pool_mask.sum(dim=1)
            return pooled.unsqueeze(1)


class ModernBertProfileEncoder(nn.Module):
    """Official Transformers ModernBERT with global or four-window mean pooling."""

    is_causal = False
    kind = "modernbert"

    def __init__(self, model: nn.Module, config: ProfileEncoderConfig) -> None:
        super().__init__()
        if config.kind != "modernbert":
            raise ValueError("ModernBertProfileEncoder requires kind='modernbert'")
        config.validate()
        model_config = getattr(model, "config", None)
        if model_config is None or getattr(model_config, "model_type", None) != "modernbert":
            raise TypeError("model must be an official Transformers ModernBERT model")
        if int(getattr(model_config, "hidden_size", -1)) != config.hidden_dim:
            raise ValueError("ModernBERT hidden size does not match encoder config")
        get_input_embeddings = getattr(model, "get_input_embeddings", None)
        input_embeddings = (
            get_input_embeddings() if callable(get_input_embeddings) else None
        )
        input_width = getattr(input_embeddings, "embedding_dim", None)
        final_norm = getattr(model, "final_norm", None)
        normalized_shape = getattr(final_norm, "normalized_shape", None)
        output_width = (
            int(normalized_shape[-1])
            if normalized_shape is not None and len(normalized_shape) == 1
            else None
        )
        if input_width != config.hidden_dim or output_width != config.hidden_dim:
            raise ValueError(
                "ModernBERT input/output widths do not match encoder config: "
                f"input={input_width}, output={output_width}, "
                f"expected={config.hidden_dim}"
            )
        if getattr(model_config, "classifier_pooling", None) != "mean":
            raise ValueError("Pinned ModernBERT config must declare mean pooling")

        self.model = model.float()
        self.model.requires_grad_(True)
        self.config = config
        self.output_dim = int(model_config.hidden_size)
        self.output_slots = 4 if config.pooling == "windowed_mean" else 1

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("encoder_input_ids must be shaped [batch, sequence]")
        if attention_mask is None:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "encoder_attention_mask and encoder_input_ids must match"
                )
            if attention_mask.dtype != torch.bool and not torch.all(
                (attention_mask == 0) | (attention_mask == 1)
            ):
                raise ValueError("encoder_attention_mask values must be zero or one")
            valid_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        if not valid_mask.any(dim=1).all():
            raise ValueError("each ModernBERT profile must contain a valid token")

        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            hidden = self.model(
                input_ids=input_ids,
                attention_mask=valid_mask,
                return_dict=True,
            ).last_hidden_state.float()
            if self.config.pooling == "windowed_mean":
                lengths = valid_mask.sum(dim=1, keepdim=True)
                widths = (lengths + 1) // 2
                # Rank valid tokens so left/right padding and masked gaps do
                # not change the windows. Ties center toward the earlier token.
                ranks = valid_mask.long().cumsum(dim=1) - 1
                middle_starts = (lengths - widths) // 2
                windows = torch.stack(
                    (
                        valid_mask,
                        valid_mask & (ranks < widths),
                        valid_mask & (ranks >= lengths - widths),
                        valid_mask
                        & (ranks >= middle_starts)
                        & (ranks < middle_starts + widths),
                    ),
                    dim=1,
                ).to(dtype=hidden.dtype)
                return torch.bmm(windows, hidden) / windows.sum(dim=2, keepdim=True)
            pool_mask = valid_mask.unsqueeze(-1).to(dtype=hidden.dtype)
            # This is the released Transformers classifier_pooling="mean"
            # operation, used directly without its task-specific head.
            pooled = (hidden * pool_mask).sum(dim=1) / pool_mask.sum(dim=1)
            return pooled.unsqueeze(1)


class ModernBERTwQFormer(nn.Module):
    """Official ModernBERT followed by lightweight learned-query pooling."""

    is_causal = False
    kind = "modernbert_qformer"

    def __init__(
        self,
        model: nn.Module,
        config: ProfileEncoderConfig,
        qformer_config: ProfileQFormerConfig,
    ) -> None:
        super().__init__()
        if config.kind != "modernbert_qformer":
            raise ValueError("ModernBERTwQFormer requires kind='modernbert_qformer'")
        if not isinstance(qformer_config, ProfileQFormerConfig):
            raise TypeError("qformer_config must be a ProfileQFormerConfig")
        config.validate()
        qformer_config.validate()
        model_config = getattr(model, "config", None)
        if model_config is None or getattr(model_config, "model_type", None) != "modernbert":
            raise TypeError("model must be an official Transformers ModernBERT model")
        if int(getattr(model_config, "hidden_size", -1)) != config.hidden_dim:
            raise ValueError("ModernBERT hidden size does not match encoder config")
        get_input_embeddings = getattr(model, "get_input_embeddings", None)
        input_embeddings = (
            get_input_embeddings() if callable(get_input_embeddings) else None
        )
        input_width = getattr(input_embeddings, "embedding_dim", None)
        final_norm = getattr(model, "final_norm", None)
        normalized_shape = getattr(final_norm, "normalized_shape", None)
        output_width = (
            int(normalized_shape[-1])
            if normalized_shape is not None and len(normalized_shape) == 1
            else None
        )
        if input_width != config.hidden_dim or output_width != config.hidden_dim:
            raise ValueError(
                "ModernBERT input/output widths do not match encoder config: "
                f"input={input_width}, output={output_width}, "
                f"expected={config.hidden_dim}"
            )
        self.model = model.float()
        self.model.requires_grad_(True)
        self.qformer = ProfileQFormer(config.hidden_dim, qformer_config)
        self.config = config
        self.qformer_config = qformer_config
        self.output_dim = int(model_config.hidden_size)
        self.output_slots = int(qformer_config.num_query_tokens)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("encoder_input_ids must be shaped [batch, sequence]")
        if attention_mask is None:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "encoder_attention_mask and encoder_input_ids must match"
                )
            if attention_mask.dtype != torch.bool and not torch.all(
                (attention_mask == 0) | (attention_mask == 1)
            ):
                raise ValueError("encoder_attention_mask values must be zero or one")
            valid_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        if not valid_mask.any(dim=1).all():
            raise ValueError("each ModernBERT profile must contain a valid token")
        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            hidden = self.model(
                input_ids=input_ids,
                attention_mask=valid_mask,
                return_dict=True,
            ).last_hidden_state.float()
            return self.qformer(hidden, valid_mask)


__all__ = [
    "GaussianProfileLatent",
    "GaussianProfilePosterior",
    "ModernBertProfileEncoder",
    "ModernBERTwQFormer",
    "ProfileEncoder",
]
