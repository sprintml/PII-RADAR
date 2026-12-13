"""Masking detected spans and checking for leftover ground-truth values."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .base import PLACEHOLDER_FORMAT, PIIDetection


def mask_text_with_detections(text: str, detections: Sequence[PIIDetection]) -> str:
    """Mask detected spans with ``[MASKED_{pii_type}]``, resolving overlaps longest-span-first."""
    masked_text, _ = mask_text_with_kept_detections(text, detections)
    return masked_text


def mask_text_with_kept_detections(
    text: str, detections: Sequence[PIIDetection]
) -> tuple[str, list[PIIDetection]]:
    """`mask_text_with_detections` plus the detections that survived overlap resolution, last-start first."""
    if not text or not detections:
        return text, []

    for det in detections:
        if not 0 <= det.start < det.end <= len(text):
            raise ValueError(
                f"Invalid detection span ({det.start}, {det.end}) for text of length "
                f"{len(text)} from {det.detector_name!r}"
            )

    sorted_detections = sorted(
        detections, key=lambda d: (d.end - d.start, d.start), reverse=True
    )

    non_overlapping: list[PIIDetection] = []
    covered_ranges: list[tuple[int, int]] = []
    for det in sorted_detections:
        is_overlapping = any(
            not (det.end <= covered_start or det.start >= covered_end)
            for covered_start, covered_end in covered_ranges
        )
        if not is_overlapping:
            non_overlapping.append(det)
            covered_ranges.append((det.start, det.end))

    # Replace from the end so earlier offsets stay valid.
    non_overlapping.sort(key=lambda d: d.start, reverse=True)
    masked_text = text
    for det in non_overlapping:
        placeholder = PLACEHOLDER_FORMAT.format(pii_type=det.pii_type)
        masked_text = masked_text[: det.start] + placeholder + masked_text[det.end :]
    return masked_text, non_overlapping


def check_remaining_pii(
    masked_text: str, user_pii: Mapping[str, Any]
) -> dict[str, Any]:
    """Case-insensitively find ground-truth values left in the masked text.

    Returns ``remaining_count``, ``remaining_types``, ``remaining_values`` and per-occurrence
    ``remaining_matches`` offsets.
    """
    remaining_types: list[str] = []
    remaining_values: list[str] = []
    remaining_matches: list[dict[str, Any]] = []

    masked_text_lower = masked_text.lower()
    for pii_type, pii_value in user_pii.items():
        if not pii_value:
            continue
        pii_value_str = str(pii_value)
        pii_lower = pii_value_str.lower()
        if pii_lower not in masked_text_lower:
            continue
        remaining_types.append(pii_type)
        remaining_values.append(pii_value_str)

        start = 0
        while True:
            pos = masked_text_lower.find(pii_lower, start)
            if pos == -1:
                break
            remaining_matches.append(
                {
                    "pii_type": pii_type,
                    "value": pii_value_str,
                    "start": pos,
                    "end": pos + len(pii_value_str),
                }
            )
            start = pos + 1

    return {
        "remaining_count": len(remaining_values),
        "remaining_types": remaining_types,
        "remaining_values": remaining_values,
        "remaining_matches": remaining_matches,
    }


def check_remaining_pii_batch(
    masked_texts: Sequence[str],
    user_piis: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Run :func:`check_remaining_pii` over parallel lists of texts and ground truths."""
    return [
        check_remaining_pii(text, pii) for text, pii in zip(masked_texts, user_piis)
    ]

