"""Sweeping document text for validated PII that no annotation covers."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Sequence
from dataclasses import dataclass

from stdnum import iban, luhn
from stdnum.us import ssn as us_ssn

from ..common.value_patterns import EMAIL_RE

from .adapters.base import RawDocument
from .taxonomy import Kind

DOTTED_QUAD_RE = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?![\w.])")
CARD_RUN_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
US_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
MAC_RE = re.compile(r"\b[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5}\b")


def _is_real_ipv4(value: str) -> bool:
    try:
        return ipaddress.IPv4Address(value).is_global
    except ValueError:
        return False


def _is_real_card(value: str) -> bool:
    digits = re.sub(r"[^0-9]", "", value)
    return 13 <= len(digits) <= 19 and luhn.is_valid(digits)


# (kind, pattern, confirmation). The confirmation is what keeps the sweep high precision.
SWEEP_RULES = (
    (Kind.EMAIL, EMAIL_RE, lambda v: "@" in v and "." in v.rsplit("@", 1)[-1]),
    (Kind.IPV4, DOTTED_QUAD_RE, _is_real_ipv4),
    (Kind.CREDIT_CARD, CARD_RUN_RE, _is_real_card),
    (Kind.SSN, US_SSN_RE, us_ssn.is_valid),
    (Kind.IBAN, IBAN_RE, iban.is_valid),
    (Kind.MAC, MAC_RE, lambda v: True),
)


@dataclass(frozen=True)
class MissingAnnotation:
    """A validated PII value found in text but covered by no annotation."""

    kind: Kind
    value: str
    start: int
    end: int

    def as_dict(self) -> dict[str, object]:
        return {"kind": str(self.kind), "value": self.value, "start": self.start, "end": self.end}


def _covered(start: int, end: int, regions: Sequence[tuple[int, int]]) -> bool:
    return any(region_start < end and start < region_end for region_start, region_end in regions)


def sweep_unannotated(document: RawDocument, *, located: Sequence[tuple[int, int]] = ()) -> list[MissingAnnotation]:
    """Validated PII in `document.text` that no gold, ignore or `located` span covers."""
    text = document.text
    if not text:
        return []
    covered = [
        (span.start, span.end) for span in document.spans if span.has_offsets
    ] + list(located)

    findings: list[MissingAnnotation] = []
    for kind, pattern, confirm in SWEEP_RULES:
        for match in pattern.finditer(text):
            value = match.group(0)
            if _covered(match.start(), match.end(), covered) or not confirm(value):
                continue
            findings.append(MissingAnnotation(kind=kind, value=value, start=match.start(), end=match.end()))
    return findings
