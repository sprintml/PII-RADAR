"""Standalone bidirectional encoder for tokenized user profiles."""

from __future__ import annotations

import math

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
            return (hidden_states * pool_mask).sum(dim=1) / pool_mask.sum(dim=1)


class ModernBertProfileEncoder(nn.Module):
    """Official Transformers ModernBERT with released masked-mean pooling."""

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
            pool_mask = valid_mask.unsqueeze(-1).to(dtype=hidden.dtype)
            # This is the released Transformers classifier_pooling="mean"
            # operation, used directly without its task-specific head.
            return (hidden * pool_mask).sum(dim=1) / pool_mask.sum(dim=1)
