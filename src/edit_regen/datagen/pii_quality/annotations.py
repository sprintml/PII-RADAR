"""Checks on the annotation itself, reported separately from whether the value is well-formed."""

from __future__ import annotations

import re
from collections.abc import Sequence

from ..common.text import MIN_UNANCHORED_LENGTH, digit_pattern, find_all
from ..common.value_patterns import normalize_text

from .adapters.base import RawSpan
from .taxonomy import Kind
from .verdict import CheckResult, Status

# Kinds whose in-text rendering may differ from the annotated value only by formatting.
DIGIT_PATTERN_KINDS = frozenset({Kind.PHONE, Kind.CREDIT_CARD, Kind.SSN, Kind.ACCOUNT_NUMBER})


def check_span_text_match(text: str, span: RawSpan) -> CheckResult:
    """Whether `text[start:end]` is the annotated value; a Unicode-normalization-only mismatch is SUSPECT."""
    if not span.has_offsets:
        return CheckResult("span_text_match", Status.UNCHECKED, "no offsets on this span")
    if not 0 <= span.start <= span.end <= len(text):
        return CheckResult("span_text_match", Status.INVALID, f"offsets outside text of length {len(text)}")
    sliced = text[span.start : span.end]
    if sliced == span.value:
        return CheckResult("span_text_match", Status.VALID)
    if normalize_text(sliced) == normalize_text(span.value):
        return CheckResult("span_text_match", Status.SUSPECT, "differs only by Unicode normalization")
    return CheckResult(
        "span_text_match",
        Status.INVALID,
        "annotated value is not the text at those offsets",
        {"in_text": sliced[:60], "annotated": span.value[:60]},
    )


def check_whitespace_edges(span: RawSpan) -> CheckResult:
    """Leading or trailing whitespace in a value makes every downstream string match unreliable."""
    if span.value != span.value.strip():
        return CheckResult("whitespace_edges", Status.SUSPECT, "value has leading or trailing whitespace")
    return CheckResult("whitespace_edges", Status.VALID)


def check_overlaps(spans: Sequence[RawSpan]) -> list[CheckResult]:
    """Overlapping annotations, reported once per overlapping pair."""
    located = sorted((s for s in spans if s.has_offsets), key=lambda s: (s.start, s.end))
    results = []
    for previous, current in zip(located, located[1:]):
        if previous.end > current.start:
            results.append(
                CheckResult(
                    "span_overlap",
                    Status.INVALID,
                    f"{previous.label} and {current.label} overlap",
                    {"first": str(previous.start), "second": str(current.start)},
                )
            )
    return results


def locate(text: str, value: str, kind: Kind, claimed: Sequence[tuple[int, int]] = ()) -> tuple[list[tuple[int, int]], CheckResult]:
    """Find a value's occurrences in text, for datasets that ship no offsets."""
    if not value.strip():
        return [], CheckResult("span_located", Status.INVALID, "empty value")
    require_boundary = len(value) < MIN_UNANCHORED_LENGTH or value.isdigit()
    hits = list(find_all(text, value, list(claimed), require_boundary=require_boundary))
    if not hits and kind in DIGIT_PATTERN_KINDS:
        pattern = digit_pattern(value)
        if pattern is not None:
            hits = [
                (m.start(), m.end())
                for m in re.finditer(pattern, text)
                if not any(
                    m.start() < claimed_end and claimed_start < m.end()
                    for claimed_start, claimed_end in claimed
                )
            ]
    if not hits:
        return [], CheckResult("span_located", Status.INVALID, "value does not occur in the text")
    if len(hits) > 1:
        return hits, CheckResult(
            "span_located", Status.SUSPECT, f"{len(hits)} occurrences", {"n_hits": str(len(hits))}
        )
    return hits, CheckResult("span_located", Status.VALID)

