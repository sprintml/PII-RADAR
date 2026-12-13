"""Masking detected spans with ``[MASKED_*]`` placeholders."""

from __future__ import annotations

from collections.abc import Sequence

from .base import PLACEHOLDER_FORMAT, PIIDetection


def mask_text_with_detections(text: str, detections: Sequence[PIIDetection]) -> str:
    """Mask detected spans with ``[MASKED_{pii_type}]``, resolving overlaps longest-span-first."""
    masked_text, _ = mask_text_with_kept_detections(text, detections)
    return masked_text


def mask_text_with_kept_detections(text: str, detections: Sequence[PIIDetection]) -> tuple[str, list[PIIDetection]]:
    """`mask_text_with_detections` plus the detections that survived overlap resolution, last-start first."""
    if not text or not detections:
        return text, []
    for det in detections:
        if not 0 <= det.start < det.end <= len(text):
            raise ValueError(
                f"Invalid detection span ({det.start}, {det.end}) for text of length "
                f"{len(text)} from {det.detector_name!r}"
            )

    kept: list[PIIDetection] = []
    for det in sorted(detections, key=lambda d: (d.end - d.start, d.start), reverse=True):
        if all(det.end <= other.start or det.start >= other.end for other in kept):
            kept.append(det)

    # Replace from the end so earlier offsets stay valid.
    kept.sort(key=lambda d: d.start, reverse=True)
    masked_text = text
    for det in kept:
        placeholder = PLACEHOLDER_FORMAT.format(pii_type=det.pii_type)
        masked_text = masked_text[: det.start] + placeholder + masked_text[det.end :]
    return masked_text, kept
