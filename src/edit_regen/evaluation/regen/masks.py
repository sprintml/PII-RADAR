"""Align per-sample PII annotations with a padded evaluation batch."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Mapping

import torch


def _pii_type_masks(
    *,
    batch: Mapping[str, Any],
    valid_mask: torch.Tensor,
    edit_mask: torch.Tensor,
    padding_side: str,
) -> dict[str, torch.Tensor]:
    """Align unpadded per-sample PII positions with a padded token batch."""
    if valid_mask.shape != edit_mask.shape or valid_mask.ndim != 2:
        raise ValueError("Valid and edit masks must have matching [B, T] shapes.")
    if padding_side not in {"left", "right"}:
        raise ValueError(f"Unsupported padding side {padding_side!r}.")
    other_fields = batch.get("other_fields")
    annotations = (
        other_fields.get("pii_positions")
        if isinstance(other_fields, Mapping)
        else None
    )
    if not isinstance(annotations, Sequence) or isinstance(
        annotations, (str, bytes)
    ):
        raise ValueError("ReGen evaluation samples must provide pii_positions.")
    batch_size, width = edit_mask.shape
    if len(annotations) != batch_size:
        raise ValueError("pii_positions must contain one mapping per batch sample.")

    masks: dict[str, torch.Tensor] = {}
    valid_lengths = valid_mask.sum(dim=1).tolist()
    for row_index, (positions_by_type, valid_length) in enumerate(
        zip(annotations, valid_lengths, strict=True)
    ):
        if not isinstance(positions_by_type, Mapping):
            try:
                positions_by_type = dict(positions_by_type)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Each pii_positions annotation must be a mapping."
                ) from error
        valid_length = int(valid_length)
        padding_offset = width - valid_length if padding_side == "left" else 0
        expected_valid = torch.zeros(width, dtype=torch.bool, device=edit_mask.device)
        expected_valid[padding_offset : padding_offset + valid_length] = True
        if not torch.equal(valid_mask[row_index], expected_valid):
            raise ValueError(
                "ReGen evaluation requires contiguous padding matching padding_side."
            )
        for raw_type, raw_positions in positions_by_type.items():
            pii_type = str(raw_type)
            if not isinstance(raw_positions, Sequence) or isinstance(
                raw_positions, (str, bytes)
            ):
                raise ValueError(
                    f"PII positions for {pii_type!r} must be an integer sequence."
                )
            positions: set[int] = set()
            for raw_position in raw_positions:
                if isinstance(raw_position, bool) or not isinstance(raw_position, int):
                    raise ValueError(
                        f"PII positions for {pii_type!r} must contain integers."
                    )
                position = int(raw_position)
                if position < 0 or position >= valid_length:
                    raise ValueError(
                        f"PII position {position} for {pii_type!r} is outside a "
                        f"sequence of length {valid_length}."
                    )
                positions.add(position + padding_offset)
            if not positions:
                continue
            type_mask = masks.setdefault(
                pii_type, torch.zeros_like(edit_mask, dtype=torch.bool)
            )
            type_mask[row_index, sorted(positions)] = True

    union = torch.zeros_like(edit_mask, dtype=torch.bool)
    for type_mask in masks.values():
        union |= type_mask
    if not torch.equal(union, edit_mask):
        raise ValueError(
            "The union of pii_positions must exactly match ground-truth edit tokens."
        )
    return masks


# The historical private name; imported directly by tests and experiments.
pii_type_masks = _pii_type_masks

__all__ = ["_pii_type_masks", "pii_type_masks"]
