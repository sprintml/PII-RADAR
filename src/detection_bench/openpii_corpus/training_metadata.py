"""Attributing a scrubber's mask to the ground-truth PII occurrence it covers."""

from collections.abc import Sequence


def overlapping_pii_type(pii_spans: Sequence[tuple[str, int, int]], start: int, end: int) -> str | None:
    """The PII type whose occurrence overlaps `[start, end)` the most, or None."""
    best_type: str | None = None
    best_overlap = 0
    for pii_type, pii_start, pii_end in pii_spans:
        if pii_end <= start or pii_start >= end:
            continue
        overlap = min(end, pii_end) - max(start, pii_start)
        if overlap > best_overlap:
            best_type, best_overlap = pii_type, overlap
    return best_type
