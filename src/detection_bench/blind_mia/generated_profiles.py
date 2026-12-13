"""Whether a value captured between template anchors ran away past a deleted anchor."""

from __future__ import annotations

import re

from .radar_slots import MAX_CANDIDATE_LENGTH

# A PII value never spans a sentence break, so a capture holding one ran past a deleted anchor. The
# word before the period must be long enough to rule out honorifics and initials ("Mrs.", "J.G.")
# and address abbreviations ("Apt."), which genuine surrogates do contain.
RUNAWAY_CAPTURE_RE = re.compile(r"[^\W\d_]{4,}\.\s|\n")


def is_runaway_capture(output: str) -> bool:
    return len(output) > MAX_CANDIDATE_LENGTH or RUNAWAY_CAPTURE_RE.search(output) is not None
