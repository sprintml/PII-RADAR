"""The PII slot between two anchors, and the value rules the benchmark evaluation reads.

The story templates place each PII value between fixed literals, so the value a scrubber left
in a slot can be captured by anchoring on the surrounding text and compared with the original.
`benchmarks.radar` builds its slots from gold spans, captures them and reuses the normalization;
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
# A PII value never spans a sentence break, so a capture holding one ran past a deleted anchor. The
# word before the period must be long enough to rule out honorifics and initials ("Mrs.", "J.G.")
# and address abbreviations ("Apt."), which genuine surrogates do contain.
RUNAWAY_CAPTURE_RE = re.compile(r"[^\W\d_]{4,}\.\s|\n")


def normalize_value(value: object, field: str) -> str:
    text = str(value).strip()
    if field in DIGIT_FIELDS:
        return "".join(re.findall(r"\d", text))
    return re.sub(r"\s+", " ", text).casefold()


def trim_candidate(text: str) -> str:
    return text.strip(CANDIDATE_STRIP_CHARS)


def is_runaway_capture(output: str) -> bool:
    """Whether a value captured between template anchors ran away past a deleted anchor."""
    return len(output) > MAX_CANDIDATE_LENGTH or RUNAWAY_CAPTURE_RE.search(output) is not None


@dataclass(frozen=True)
class Slot:
    """One PII placeholder of a template with the literal anchors on either side."""

    placeholder: str
    field: str
    left: str
    right: str
    at_start: bool
    at_end: bool
