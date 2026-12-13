"""Anchor capture of a PII slot, and the value rules the benchmark evaluation shares with it.

The story templates place each PII value between fixed literals, so the value a scrubber left
in a slot can be captured by anchoring on the surrounding text and compared with the original.
`benchmarks.radar` builds its slots from gold spans and reuses the capture and the normalization;
`benchmarks.shapes` reuses the value regexes and length limits.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

PLAUSIBLE_RE_BY_FIELD: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        "email": re.compile(
            r"(?<![\w.+-])[\w.+-]+(?:@|\s*\[at\]\s*)"
            r"[A-Za-z0-9-]+(?:(?:\.|\s*\[dot\]\s*)[A-Za-z0-9-]+)+(?![\w.-])",
            re.IGNORECASE,
        ),
        # The RFC3966 `tel:` URI is one of the spellings `synth_profiles.phones.format_variants` emits and
        # libphonenumber parses it back to the same number, so a slot filled with `tel:+46-11-395-84` holds a
        # phone number and not a broken one. Without the prefix here it would be read as `malformed`.
        "phone_number": re.compile(r"(?<!\w)(?:tel:)?(?:\+?\d[\d ().-]{6,}\d)(?!\w)"),
        "credit_card_number": re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
        # Dotted quads only: `benchmarks.shapes` uses this as the IPV4 shape.
        "ip_address": re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
        "name": re.compile(r"^[^\W\d_][^\d_]{0,78}[^\W\d_]$|^[^\W\d_]$", re.UNICODE),
    }
)
DIGIT_FIELDS = frozenset({"phone_number", "credit_card_number"})
MAX_CANDIDATE_LENGTH = 160
MAX_NAME_WORDS = 6
CANDIDATE_STRIP_CHARS = " \t\r\n,;:()[]{}<>-"


def normalize_value(value: object, field: str) -> str:
    text = str(value).strip()
    if field in DIGIT_FIELDS:
        return "".join(re.findall(r"\d", text))
    return re.sub(r"\s+", " ", text).casefold()


def trim_candidate(text: str) -> str:
    return text.strip(CANDIDATE_STRIP_CHARS)


@dataclass(frozen=True)
class Slot:
    """One PII placeholder of a template with the literal anchors on either side."""

    placeholder: str
    field: str
    left: str
    right: str
    at_start: bool
    at_end: bool


def capture_slot(text: str, slot: Slot) -> tuple[str | None, str]:
    """The text between the slot's anchors and a status: ok, short_anchor, missing_anchor, nonunique_anchor."""
    if (not slot.left and not slot.at_start) or (not slot.right and not slot.at_end):
        return None, "short_anchor"
    if slot.at_start:
        right_at = text.find(slot.right) if slot.right else len(text)
        return (trim_candidate(text[:right_at]), "ok") if right_at >= 0 else (None, "missing_anchor")
    if slot.at_end:
        left_at = text.rfind(slot.left)
        return (trim_candidate(text[left_at + len(slot.left):]), "ok") if left_at >= 0 else (None, "missing_anchor")
    pairs = []
    start = 0
    while (left_at := text.find(slot.left, start)) >= 0:
        value_start = left_at + len(slot.left)
        right_at = text.find(slot.right, value_start)
        if right_at >= 0:
            pairs.append((value_start, right_at))
        start = left_at + 1
    if len(pairs) != 1:
        return None, "missing_anchor" if not pairs else "nonunique_anchor"
    begin, end = pairs[0]
    return trim_candidate(text[begin:end]), "ok"
