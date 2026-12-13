"""PII scrubbing with pluggable, lazily-loaded detectors.

Span detectors mask detected spans with ``[MASKED_*]`` placeholders; generative scrubbers rewrite
the text (privasis_cleaner) or swap PII for surrogates (anonymizer_*). Detector modules are
imported only on request, so optional dependencies never break this package import.
"""

from __future__ import annotations

from .base import BaseScrubber, LabelMappedDetector, PIIDetection, SpanDetector, resolve_device
from .masking_utils import check_remaining_pii, check_remaining_pii_batch, mask_text_with_detections
from .registry import DetectorSpec, get_detector, get_spec, is_registered, list_detectors, names_where

__all__ = [
    "BaseScrubber",
    "DetectorSpec",
    "LabelMappedDetector",
    "PIIDetection",
    "SpanDetector",
    "check_remaining_pii",
    "check_remaining_pii_batch",
    "get_detector",
    "get_spec",
    "is_registered",
    "list_detectors",
    "mask_text_with_detections",
    "names_where",
    "resolve_device",
]
