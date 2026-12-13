"""The names the replacement-shape modules share: the reference rows, the two grades and the word-shape bucket.

An invalid surrogate is described by what it is shaped like instead (`shapes.looks_like`); the word shapes (a name, a
place, an address, a handle) all mean "words, no structure" in a structured slot and are reported as one bucket,
`TEXT`.
"""

from __future__ import annotations

from .variety import GOLD  # noqa: F401  (re-exported for the modules that draw the reference)

VALID = "valid"
INVALID = "invalid"
TEXT = "TEXT"
TEXT_KINDS = frozenset({"PERSON_NAME", "CITY", "COUNTRY", "STREET", "ADDRESS", "USERNAME"})
