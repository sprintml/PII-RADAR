# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class PIIDetection:
    """A single detected PII span with character offsets into the original text."""
    pii_type: str
    value: str
    start: int
    end: int
    score: float
    detector_name: str
