"""Packed batches for PII-RADAR: run a whole batch as one row of real tokens, with no padding.

A padded batch spends compute on padding tokens. Packing puts every document of the batch end to end in one
row. FlexAttention (PyTorch >= 2.5, compiled through Triton) then lets each token attend only to tokens of its
own document. On one A40 this made PII-RADAR about 1.4 times faster
(`bash_scripts/detection_bench/profile_radar_speedups.sbatch`).

The rewrites are not bit-identical to the padded path: the attention kernel differs, so a few gate scores
move by up to about 0.17 (`outputs/detection_bench/radar_profile/a40/`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

FLEX_ATTENTION = "flex_attention"


def packed_backbone(model: Any) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """A drop-in for the model's `_backbone` that runs the padded batch as one padding-free row.

    It returns the token states in the padded layout, because the model's `_decode` reads that layout.
    """
    from torch.nn.attention.flex_attention import create_block_mask

    position_limit = getattr(model.config.llm_config, "max_position_embeddings", None)

    def backbone(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        valid = attention_mask.bool()
        lengths = valid.sum(dim=1)
        # The padded backbone refuses the same documents.
        if position_limit is not None and int(lengths.max()) > int(position_limit):
            raise ValueError("document plus profile prefix exceeds the decoder position limit")
        total = int(lengths.sum())
        document_of = torch.repeat_interleave(torch.arange(len(lengths), device=input_ids.device), lengths)
        starts = torch.cumsum(lengths, dim=0) - lengths
        # Positions restart at 0 for each document, as in the padded path.
        positions = torch.arange(total, device=input_ids.device) - starts[document_of]

        def same_document(_batch: Any, _head: Any, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
            return document_of[query] == document_of[key]

        block_mask = create_block_mask(same_document, None, None, total, total, device=input_ids.device)
        packed = model.model(
            input_ids=input_ids[valid][None],
            attention_mask=block_mask,
            position_ids=positions[None],
            use_cache=False,
        ).last_hidden_state[0]
        hidden = packed.new_zeros((*input_ids.shape, packed.shape[-1]))
        hidden[valid] = packed
        return hidden

    return backbone


def use_packed_batches(model: Any) -> None:
    """Switch a loaded PII-RADAR model to packed batches."""
    model.model.config._attn_implementation = FLEX_ATTENTION
    model._backbone = packed_backbone(model)
