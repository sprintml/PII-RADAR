"""Projection from profile-encoder states into an LLM embedding space."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.edit_regen.config import ProfileProjectorConfig


def _embedding_rms(embedding_layer: nn.Embedding) -> Tensor:
    """Return the global FP32 RMS of an embedding table as a detached scalar."""
    weight = embedding_layer.weight.detach()
    return weight.to(dtype=torch.float32).square().mean().sqrt().to(
        device=weight.device,
        dtype=torch.float32,
    )


class ProfileProjector(nn.Module):
    """Map one pooled encoder state into the decoder token-embedding space."""

    def __init__(
        self,
        input_dim: int,
        embedding_layer: nn.Embedding,
        config: ProfileProjectorConfig,
    ) -> None:
        super().__init__()
        if isinstance(input_dim, bool) or not isinstance(input_dim, int):
            raise TypeError("input_dim must be an integer")
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if not isinstance(embedding_layer, nn.Embedding):
            raise TypeError("embedding_layer must be an nn.Embedding")
        if not isinstance(config, ProfileProjectorConfig):
            raise TypeError("config must be a ProfileProjectorConfig")
        config.validate()

        self.config = config
        self.input_dim = input_dim
        self.output_dim = int(embedding_layer.embedding_dim)

        factory_kwargs = {
            "device": embedding_layer.weight.device,
            "dtype": torch.float32,
        }
        self.input_projection = nn.Linear(
            input_dim,
            config.intermediate_dim,
            **factory_kwargs,
        )
        self.activation = nn.SiLU()
        self.output_projection = nn.Linear(
            config.intermediate_dim,
            self.output_dim,
            **factory_kwargs,
        )
        self.output_norm = nn.RMSNorm(
            self.output_dim,
            eps=config.rms_norm_eps,
            elementwise_affine=True,
            **factory_kwargs,
        )

        if config.alpha_init is None:
            initial_alpha = _embedding_rms(embedding_layer)
        else:
            initial_alpha = torch.tensor(config.alpha_init, **factory_kwargs)
        self.alpha = nn.Parameter(initial_alpha)

    def forward(self, pooled_representation: Tensor) -> Tensor:
        """Return projected states shaped ``[batch, decoder embedding]``."""
        if not isinstance(pooled_representation, Tensor):
            raise TypeError("pooled_representation must be a Tensor")
        if pooled_representation.ndim != 3:
            raise ValueError(
                "pooled_representation must be shaped [batch, slots, input_dim]"
            )
        if pooled_representation.shape[-1] != self.input_dim:
            raise ValueError(
                "pooled_representation width must match input_dim: "
                f"{pooled_representation.shape[-1]} != {self.input_dim}"
            )

        with torch.autocast(
            device_type=pooled_representation.device.type,
            enabled=False,
        ):
            projected = pooled_representation.to(dtype=torch.float32)
            projected = self.input_projection(projected)
            projected = self.activation(projected)
            projected = self.output_projection(projected)
            projected = self.output_norm(projected)
            return self.alpha * projected
