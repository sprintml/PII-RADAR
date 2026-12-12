"""Offset validation of an upstream OpenPII row's `privacy_mask`, which the OpenPII template builder relies on."""

from __future__ import annotations

from collections.abc import Mapping

REJECT_OFFSET_MISMATCH = "offset_mismatch"
REJECT_OVERLAP = "overlapping_spans"


def validated_mask(text: str, raw_mask: object) -> list[Mapping[str, object]] | str:
    """The row's privacy-mask spans sorted by offset, or a rejection code on bad offsets/overlaps."""
    mask = sorted(raw_mask or (), key=lambda span: int(span["start"]))
    previous_end = 0
    for span in mask:
        start, end = int(span["start"]), int(span["end"])
        if text[start:end] != str(span["value"]):
            return REJECT_OFFSET_MISMATCH
        if start < previous_end:
            return REJECT_OVERLAP
        previous_end = end
    return mask
