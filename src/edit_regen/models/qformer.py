"""Lightweight learned-query pooling over encoder token states."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.edit_regen.config import ProfileQFormerConfig


class ProfileQFormer(nn.Module):
    """One self/cross-attention block producing fixed profile slots."""

    def __init__(self, hidden_dim: int, config: ProfileQFormerConfig) -> None:
        super().__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        if not isinstance(config, ProfileQFormerConfig):
            raise TypeError("config must be a ProfileQFormerConfig")
        config.validate()
        if hidden_dim % config.num_attention_heads:
            raise ValueError("hidden_dim must be divisible by num_attention_heads")
        self.hidden_dim = int(hidden_dim)
        self.config = config
        factory = {"dtype": torch.float32}
        self.query_tokens = nn.Parameter(
            torch.empty(config.num_query_tokens, hidden_dim, **factory)
        )
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        self.query_norm = nn.LayerNorm(hidden_dim, eps=config.layer_norm_eps, **factory)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim,
            config.num_attention_heads,
            dropout=config.dropout,
            batch_first=True,
            **factory,
        )
        self.cross_query_norm = nn.LayerNorm(
            hidden_dim, eps=config.layer_norm_eps, **factory
        )
        self.memory_norm = nn.LayerNorm(hidden_dim, eps=config.layer_norm_eps, **factory)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            config.num_attention_heads,
            dropout=config.dropout,
            batch_first=True,
            **factory,
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim, eps=config.layer_norm_eps, **factory)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, config.intermediate_dim, **factory),
            nn.SiLU(),
            nn.Linear(config.intermediate_dim, hidden_dim, **factory),
        )
        self.output_norm = nn.LayerNorm(hidden_dim, eps=config.layer_norm_eps, **factory)

    @property
    def output_slots(self) -> int:
        return int(self.config.num_query_tokens)

    def forward(self, memory: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        if memory.ndim != 3 or memory.shape[-1] != self.hidden_dim:
            raise ValueError("memory must be shaped [batch, sequence, hidden_dim]")
        batch_size, sequence_length, _ = memory.shape
        if batch_size == 0 or sequence_length == 0:
            raise ValueError("memory must contain a non-empty batch and sequence")
        if attention_mask is None:
            valid = torch.ones(
                (batch_size, sequence_length), device=memory.device, dtype=torch.bool
            )
        else:
            if attention_mask.shape != memory.shape[:2]:
                raise ValueError("attention_mask must match memory batch and sequence")
            if attention_mask.dtype != torch.bool and not torch.all(
                (attention_mask == 0) | (attention_mask == 1)
            ):
                raise ValueError("attention_mask values must be zero or one")
            valid = attention_mask.to(device=memory.device, dtype=torch.bool)
        if not valid.any(dim=1).all():
            raise ValueError("each memory row must contain at least one valid token")

        with torch.autocast(device_type=memory.device.type, enabled=False):
            values = memory.float()
            queries = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)
            normalized = self.query_norm(queries)
            attended, _ = self.self_attention(
                normalized, normalized, normalized, need_weights=False
            )
            queries = queries + attended
            normalized_queries = self.cross_query_norm(queries)
            normalized_memory = self.memory_norm(values)
            attended, _ = self.cross_attention(
                normalized_queries,
                normalized_memory,
                normalized_memory,
                key_padding_mask=~valid,
                need_weights=False,
            )
            queries = queries + attended
            queries = queries + self.ffn(self.ffn_norm(queries))
            return self.output_norm(queries)


__all__ = ["ProfileQFormer"]
