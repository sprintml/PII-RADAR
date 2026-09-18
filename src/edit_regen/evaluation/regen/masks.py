"""Align per-sample PII annotations with a padded evaluation batch.

An annotated type is either *targeted* -- the editor rewrites it, so its tokens
are the ground-truth edits -- or *off target*: PII the profile schema has no
field for, which the editor is trained to copy and which is therefore scored as
a copy target, not as a missed edit. The dataset decides which is which and
resolves any token the two share in favour of the edit, so here the split is
read back off the edit mask and the contract is asserted.

Two views of the same annotations live here. :func:`_pii_type_masks` builds the
per-type token masks, which is what the copy-target rates are measured over.
:func:`_pii_type_spans` keeps each annotated PII as its own group of tokens,
which is what detection is scored over: a PII counts as found only when the
gate marks all of it, and that question has no answer once the occurrences of a
type have been merged into one mask.
"""

from __future__ import annotations

from collections.abc import Container, Sequence
from typing import Any, Mapping

import torch


def _padding_offsets(
    valid_mask: torch.Tensor, padding_side: str
) -> tuple[list[int], list[int]]:
    """Where each row's unpadded tokens start, and how many there are.

    Annotations index the unpadded sequence, so every position has to be
    shifted by whatever the collator prepended. Contiguous padding on the
    declared side is a precondition, not a hope: a row padded any other way
    would shift some positions and not others, and the resulting masks would
    be silently wrong rather than empty.
    """
    if valid_mask.ndim != 2:
        raise ValueError("The valid mask must have a [B, T] shape.")
    if padding_side not in {"left", "right"}:
        raise ValueError(f"Unsupported padding side {padding_side!r}.")
    width = valid_mask.shape[1]
    lengths = [int(length) for length in valid_mask.sum(dim=1).tolist()]
    offsets = []
    for row_index, valid_length in enumerate(lengths):
        padding_offset = width - valid_length if padding_side == "left" else 0
        expected_valid = torch.zeros(width, dtype=torch.bool, device=valid_mask.device)
        expected_valid[padding_offset : padding_offset + valid_length] = True
        if not torch.equal(valid_mask[row_index], expected_valid):
            raise ValueError(
                "ReGen evaluation requires contiguous padding matching padding_side."
            )
        offsets.append(padding_offset)
    return offsets, lengths


def _pii_type_masks(
    *,
    batch: Mapping[str, Any],
    valid_mask: torch.Tensor,
    edit_mask: torch.Tensor,
    padding_side: str,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Align unpadded per-sample PII positions with a padded token batch.

    Returns the targeted masks, whose union is exactly ``edit_mask``, and the
    off-target masks, which are disjoint from it.
    """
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
    offsets, valid_lengths = _padding_offsets(valid_mask, padding_side)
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
        padding_offset = offsets[row_index]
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

    targeted: dict[str, torch.Tensor] = {}
    off_target: dict[str, torch.Tensor] = {}
    union = torch.zeros_like(edit_mask, dtype=torch.bool)
    for pii_type, type_mask in masks.items():
        edited = type_mask & edit_mask
        if torch.equal(edited, type_mask):
            targeted[pii_type] = type_mask
            union |= type_mask
        elif not edited.any():
            off_target[pii_type] = type_mask
        else:
            raise ValueError(
                f"PII positions for {pii_type!r} are partly edits and partly "
                "copies; the dataset must assign each token to one of them."
            )
    if not torch.equal(union, edit_mask):
        raise ValueError(
            "The union of pii_positions must exactly match ground-truth edit tokens."
        )
    return targeted, off_target


def _pii_type_spans(
    *,
    batch: Mapping[str, Any],
    valid_mask: torch.Tensor,
    padding_side: str,
    keep_types: Container[str],
) -> dict[str, list[tuple[int, tuple[int, ...]]]]:
    """Group one batch's annotations into the individual PII they came from.

    :func:`_pii_type_masks` answers "is this token PII of type T". This answers
    "which tokens make up each annotated T", which a mask cannot express: two
    occurrences of a type share one mask, so a score built on masks can only
    count tokens. Returned positions are in padded batch coordinates, one tuple
    per annotated instance, restricted to ``keep_types``.
    """
    other_fields = batch.get("other_fields")
    annotations = (
        other_fields.get("pii_spans") if isinstance(other_fields, Mapping) else None
    )
    if not isinstance(annotations, Sequence) or isinstance(annotations, (str, bytes)):
        raise ValueError(
            "Span-level detection scoring requires pii_spans on every sample; "
            "the dataset is emitting only the flattened pii_positions."
        )
    batch_size = valid_mask.shape[0]
    if len(annotations) != batch_size:
        raise ValueError("pii_spans must contain one mapping per batch sample.")
    offsets, valid_lengths = _padding_offsets(valid_mask, padding_side)

    spans: dict[str, list[tuple[int, tuple[int, ...]]]] = {}
    for row_index, (spans_by_type, valid_length) in enumerate(
        zip(annotations, valid_lengths, strict=True)
    ):
        if not isinstance(spans_by_type, Mapping):
            try:
                spans_by_type = dict(spans_by_type)
            except (TypeError, ValueError) as error:
                raise ValueError("Each pii_spans annotation must be a mapping.") from error
        padding_offset = offsets[row_index]
        for raw_type, raw_spans in spans_by_type.items():
            pii_type = str(raw_type)
            if pii_type not in keep_types:
                continue
            for raw_span in raw_spans:
                if not isinstance(raw_span, Sequence) or isinstance(
                    raw_span, (str, bytes)
                ):
                    raise ValueError(
                        f"Each span for {pii_type!r} must be an integer sequence."
                    )
                positions = set()
                for raw_position in raw_span:
                    if isinstance(raw_position, bool) or not isinstance(
                        raw_position, int
                    ):
                        raise ValueError(
                            f"Span positions for {pii_type!r} must contain integers."
                        )
                    position = int(raw_position)
                    if position < 0 or position >= valid_length:
                        raise ValueError(
                            f"Span position {position} for {pii_type!r} is outside a "
                            f"sequence of length {valid_length}."
                        )
                    positions.add(position + padding_offset)
                if positions:
                    spans.setdefault(pii_type, []).append(
                        (row_index, tuple(sorted(positions)))
                    )
    return spans


# The historical private name; imported directly by tests and experiments.
pii_type_masks = _pii_type_masks

__all__ = ["_pii_type_masks", "_pii_type_spans", "pii_type_masks"]
