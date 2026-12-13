"""Checks on the annotation itself, reported apart from the value: offsets, overlaps, and validated PII left
unannotated."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Sequence

from stdnum import iban, luhn
from stdnum.us import ssn as us_ssn

from ..common.text import MIN_UNANCHORED_LENGTH, digit_pattern, find_all, overlaps_any
from ..common.value_patterns import EMAIL_RE, NON_DIGITS_RE, normalize_text

from .adapters.base import RawDocument, RawSpan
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


def overlapping_pairs(spans: Sequence[RawSpan]) -> list[tuple[str, dict[str, str]]]:
    """`(detail, evidence)` for each pair of neighbouring annotations that overlap."""
    located = sorted((s for s in spans if s.has_offsets), key=lambda s: (s.start, s.end))
    return [
        (f"{previous.label} and {current.label} overlap", {"first": str(previous.start), "second": str(current.start)})
        for previous, current in zip(located, located[1:])
        if previous.end > current.start
    ]


def locate(
    text: str, value: str, kind: Kind, claimed: Sequence[tuple[int, int]] = ()
) -> tuple[list[tuple[int, int]], CheckResult]:
    """Find a value's occurrences in text, for datasets that ship no offsets."""
    if not value.strip():
        return [], CheckResult("span_located", Status.INVALID, "empty value")
    require_boundary = len(value) < MIN_UNANCHORED_LENGTH or value.isdigit()
    hits = list(find_all(text, value, list(claimed), require_boundary=require_boundary))
    pattern = digit_pattern(value) if not hits and kind in DIGIT_PATTERN_KINDS else None
    if pattern is not None:
        matches = re.finditer(pattern, text)
        hits = [(m.start(), m.end()) for m in matches if not overlaps_any(m.start(), m.end(), claimed)]
    if not hits:
        return [], CheckResult("span_located", Status.INVALID, "value does not occur in the text")
    if len(hits) > 1:
        return hits, CheckResult("span_located", Status.SUSPECT, f"{len(hits)} occurrences", {"n_hits": str(len(hits))})
    return hits, CheckResult("span_located", Status.VALID)


def _is_real_ipv4(value: str) -> bool:
    try:
        return ipaddress.IPv4Address(value).is_global
    except ValueError:
        return False


def _is_real_card(value: str) -> bool:
    digits = NON_DIGITS_RE.sub("", value)
    return 13 <= len(digits) <= 19 and luhn.is_valid(digits)


# (kind, pattern, confirmation). The confirmation is what keeps the sweep high precision.
SWEEP_RULES = (
    (Kind.EMAIL, EMAIL_RE, lambda v: "@" in v and "." in v.rsplit("@", 1)[-1]),
    (Kind.IPV4, re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?![\w.])"), _is_real_ipv4),
    (Kind.CREDIT_CARD, re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"), _is_real_card),
    (Kind.SSN, re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), us_ssn.is_valid),
    (Kind.IBAN, re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"), iban.is_valid),
    (Kind.MAC, re.compile(r"\b[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5}\b"), lambda v: True),
)


def sweep_unannotated(document: RawDocument, *, located: Sequence[tuple[int, int]] = ()) -> list[dict[str, object]]:
    """Validated PII in `document.text` that no gold, ignore or `located` span covers, as `{kind, value, start,
    end}`."""
    if not document.text:
        return []
    covered = [(span.start, span.end) for span in document.spans if span.has_offsets] + list(located)
    return [
        {"kind": str(kind), "value": match.group(0), "start": match.start(), "end": match.end()}
        for kind, pattern, confirm in SWEEP_RULES
        for match in pattern.finditer(document.text)
        if not overlaps_any(match.start(), match.end(), covered) and confirm(match.group(0))
    ]
