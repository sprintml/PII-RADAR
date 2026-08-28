"""Standalone bidirectional encoder for tokenized user profiles."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from src.edit_regen.config import ProfileEncoderConfig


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
    """Encode a tokenized profile into one hidden-width representation."""

    is_causal = False

    def __init__(
        self,
        embedding_layer: nn.Embedding,
        config: ProfileEncoderConfig,
        *,
        marker_token_ids: Sequence[int] = (),
    ) -> None:
        super().__init__()
        if not isinstance(embedding_layer, nn.Embedding):
            raise TypeError("embedding_layer must be an nn.Embedding")
        if not isinstance(config, ProfileEncoderConfig):
            raise TypeError("config must be a ProfileEncoderConfig")
        config.validate()

        self.config = config
        self.embedding_layer = embedding_layer
        self.embedding_layer.requires_grad_(not config.freeze_embedding)
        self.embedding_dim = int(embedding_layer.embedding_dim)

        normalized_marker_ids = tuple(marker_token_ids)
        if any(
            isinstance(token_id, bool)
            or not isinstance(token_id, int)
            or not 0 <= token_id < embedding_layer.num_embeddings
            for token_id in normalized_marker_ids
        ):
            raise ValueError("marker_token_ids must contain in-range integer IDs")
        if len(set(normalized_marker_ids)) != len(normalized_marker_ids):
            raise ValueError("marker_token_ids must be unique")

        factory_kwargs = {
            "device": embedding_layer.weight.device,
            "dtype": embedding_layer.weight.dtype,
        }
        self.down_projection = nn.Linear(
            self.embedding_dim,
            config.hidden_dim,
            **factory_kwargs,
        )
        self.register_buffer(
            "marker_token_ids",
            torch.tensor(
                normalized_marker_ids,
                device=embedding_layer.weight.device,
                dtype=torch.long,
            ),
            persistent=False,
        )
        if normalized_marker_ids:
            self.marker_embedding_offsets = nn.Parameter(
                torch.zeros(
                    len(normalized_marker_ids),
                    self.embedding_dim,
                    **factory_kwargs,
                )
            )
        else:
            self.register_parameter("marker_embedding_offsets", None)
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
        """Return one mask-pooled representation shaped ``[batch, hidden]``."""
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

        hidden_states = self.embedding_layer(input_ids)
        if self.marker_embedding_offsets is not None:
            marker_matches = input_ids.unsqueeze(-1).eq(self.marker_token_ids)
            hidden_states = hidden_states + (
                marker_matches.to(dtype=hidden_states.dtype)
                @ self.marker_embedding_offsets
            )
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
        return (hidden_states * pool_mask).sum(dim=1) / pool_mask.sum(dim=1)
