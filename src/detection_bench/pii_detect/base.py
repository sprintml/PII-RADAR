"""Base abstractions for PII scrubbers.

``BaseScrubber`` turns a batch of texts into sanitized texts; ``SpanDetector`` first detects
``PIIDetection`` spans and shares one overlap-aware masking implementation.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

logger = logging.getLogger(__name__)

PLACEHOLDER_FORMAT = "[MASKED_{pii_type}]"


@dataclass(frozen=True)
class PIIDetection:
    """A single detected PII span with character offsets into the original text."""

    pii_type: str
    value: str
    start: int
    end: int
    score: float
    detector_name: str


def resolve_device(device: str | None) -> str:
    """Resolve a torch-style device string, defaulting to CUDA when available."""
    if device is not None:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def split_device(device: str | None) -> tuple[str, int | None]:
    """`("cpu", None)` or `("cuda", index | None)` from `resolve_device`; ValueError otherwise."""
    resolved = resolve_device(device)
    kind, _, index = resolved.partition(":")
    if kind not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device {device!r}; expected 'cpu' or 'cuda[:N]'.")
    return kind, int(index) if index else None


def coerce_texts(texts: Sequence[object]) -> list[str]:
    """Plain strings for a batch: None becomes '' and anything else is `str()`-ed."""
    return ["" if t is None else (t if isinstance(t, str) else str(t)) for t in texts]


def nonblank_indices(texts: Sequence[str]) -> list[int]:
    return [i for i, text in enumerate(texts) if text.strip()]


def require_same_length(name: str, produced: int, expected: int, *, what: str = "result groups", per: str = "texts") -> None:
    """One output per input is the batch contract; a miscount would misattribute silently."""
    if produced != expected:
        raise ValueError(f"{name} returned {produced} {what} for {expected} {per}")


def replacements_column(ledgers: Sequence[Sequence[Mapping[str, object]]]) -> list[str]:
    """One JSON string per document. A string keeps the Arrow schema flat across empty and full rows."""
    return [json.dumps(list(ledger), ensure_ascii=False) for ledger in ledgers]


def pipeline_device_index(device: str | None) -> int:
    """Map a torch device string to the ``transformers.pipeline`` integer: -1 is CPU, otherwise a CUDA index."""
    resolved = resolve_device(device)
    if resolved == "cpu":
        return -1
    if resolved.startswith("cuda"):
        if ":" in resolved:
            return int(resolved.split(":", 1)[1])
        return 0
    raise ValueError(f"Unsupported device {device!r}; expected 'cpu' or 'cuda[:N]'.")


def coerce_token_classification_batches(
    raw_output: object,
    n_texts: int,
) -> list[list[Mapping[str, object]]]:
    """One span list per text; a single-text pipeline call returns a flat list, a batch call a list of lists."""
    if n_texts <= 0:
        return []
    materialized: list[object]
    if isinstance(raw_output, list):
        materialized = raw_output
    else:
        materialized = list(raw_output)  # type: ignore[arg-type]
    if n_texts == 1:
        if materialized and isinstance(materialized[0], dict):
            return [materialized]  # type: ignore[return-value]
        if materialized and isinstance(materialized[0], list):
            return [list(materialized[0])]  # type: ignore[arg-type]
        return [[]]
    return [list(batch) if isinstance(batch, list) else [] for batch in materialized]


def normalize_pii_label(
    raw_label: str,
    label_mapping: Mapping[str, str],
    warned_labels: set[str],
    detector_name: str,
) -> str:
    """Map a raw label to a PII type; unmapped labels are uppercased and kept, warned once per (detector, label)."""
    upper = raw_label.upper()
    mapped = label_mapping.get(upper)
    if mapped is not None:
        return mapped
    if upper not in warned_labels:
        warned_labels.add(upper)
        logger.warning(
            "Detector '%s' produced unmapped label '%s'; keeping it as '%s'. "
            "Extend the detector's label_mapping to normalize it.",
            detector_name,
            raw_label,
            upper,
        )
    return upper


def merge_overlapping_detections(text: str, detections: Sequence[PIIDetection]) -> list[PIIDetection]:
    """Merge overlapping or touching spans of the same type (window-boundary duplicates)."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda det: (det.start, det.end))
    merged: list[PIIDetection] = [ordered[0]]
    for det in ordered[1:]:
        prev = merged[-1]
        if det.pii_type == prev.pii_type and det.detector_name == prev.detector_name and det.start <= prev.end:
            end = max(prev.end, det.end)
            merged[-1] = PIIDetection(
                pii_type=prev.pii_type,
                value=text[prev.start : end],
                start=prev.start,
                end=end,
                score=max(prev.score, det.score),
                detector_name=prev.detector_name,
            )
            continue
        merged.append(det)
    return merged


class BaseScrubber(ABC):
    """Anything that maps a batch of texts to a batch of sanitized texts."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Registry-facing scrubber name."""

    @property
    def cache_key(self) -> str:
        """Stable identity used for dataset fingerprinting; override to include model/config."""
        return self.name

    @abstractmethod
    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        """Return the texts with PII removed or masked, preserving order."""

    def scrub(self, text: str) -> str:
        """Scrub a single text (convenience wrapper around :meth:`scrub_batch`)."""
        return self.scrub_batch([text])[0]

    def scrub_batch_detailed(self, texts: Sequence[str]) -> tuple[list[str], Mapping[str, list[object]]]:
        """Scrub and also return per-record side columns, one list per column name; the default adds none."""
        return self.scrub_batch(texts), {}


class SpanDetector(BaseScrubber):
    """Scrubber that detects PII spans and masks them with ``[MASKED_*]`` placeholders."""

    @property
    @abstractmethod
    def supported_entities(self) -> tuple[str, ...]:
        """Normalized PII types this detector can emit."""

    @abstractmethod
    def detect_batch(self, texts: Sequence[str]) -> list[list[PIIDetection]]:
        """Detect PII spans for each text; blank texts yield empty lists."""

    def detect(self, text: str) -> list[PIIDetection]:
        """Detect PII spans in a single text."""
        return self.detect_batch([text])[0]

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        from .masking_utils import mask_text_with_detections

        text_batch = list(texts)
        all_detections = self.detect_batch(text_batch)
        require_same_length(f"{self.name}.detect_batch", len(all_detections), len(text_batch))
        return [
            mask_text_with_detections(text, detections)
            for text, detections in zip(text_batch, all_detections)
        ]


class LabelMappedDetector(SpanDetector):
    """A span detector whose raw labels are normalized through a per-detector mapping.

    Subclasses implement `_detect_nonblank` over the texts that reach the model; blanks are
    scattered back as empty lists unless `skips_blank` is False.
    """

    default_label_mapping: ClassVar[Mapping[str, str]] = {}
    skips_blank: ClassVar[bool] = True

    def _init_labels(self, label_mapping: Mapping[str, str] | None) -> None:
        self._label_mapping: dict[str, str] = dict(label_mapping or self.default_label_mapping)
        self._warned_labels: set[str] = set()

    @property
    def supported_entities(self) -> tuple[str, ...]:
        return tuple(sorted(set(self._label_mapping.values())))

    def _label(self, raw: str) -> str:
        return normalize_pii_label(raw, self._label_mapping, self._warned_labels, self.name)

    def _span(self, text: str, start: object, end: object, raw_label: str, score: object = 1.0) -> PIIDetection | None:
        """Bounds-checked detection over `text`; None for empty, reversed or out-of-range spans."""
        try:
            start_index, end_index = int(start), int(end)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if start_index < 0 or end_index <= start_index or end_index > len(text):
            return None
        try:
            confidence = float(score)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            confidence = 0.0
        return PIIDetection(
            pii_type=self._label(raw_label),
            value=text[start_index:end_index],
            start=start_index,
            end=end_index,
            score=confidence,
            detector_name=self.name,
        )

    @abstractmethod
    def _detect_nonblank(self, texts: Sequence[str]) -> list[list[PIIDetection]]:
        """One detection list per input text; every text is a non-empty string."""

    def detect_batch(self, texts: Sequence[str]) -> list[list[PIIDetection]]:
        normalized = coerce_texts(texts)
        if not normalized:
            return []
        indices = nonblank_indices(normalized) if self.skips_blank else list(range(len(normalized)))
        all_detections: list[list[PIIDetection]] = [[] for _ in normalized]
        if not indices:
            return all_detections
        results = self._detect_nonblank([normalized[i] for i in indices])
        require_same_length(f"{self.name}._detect_nonblank", len(results), len(indices))
        for index, detections in zip(indices, results):
            all_detections[index] = detections
        return all_detections
