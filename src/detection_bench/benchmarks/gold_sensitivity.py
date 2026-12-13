"""Retire gold spans that annotate something nobody would call personal data.

The external benchmarks label whatever their template slot or attribute key held, and part of it is not sensitive
on its own. pii-masking-300k files a bare house number under ``BUILDING`` (``617``) and a state under ``STATE``
(``ENG``, ``KY``, ``Toscana``), which its export maps onto BUILDING_NUMBER and CITY; Privasis-Zero puts the free
text of its ``location`` / ``city`` keys under CITY (``main kitchen of the Harare Culinary Institute``, ``Kenya's
public health sector``) and, under its ``*_address`` keys, next to the postal address also each of its parts and
whatever else the writer mentioned (``AHMEDABAD``, ``Cedars-Sinai Medical Center``, ``Helsingin Sanomat``); REDACT
annotates a birthplace as the verb phrase that states it (``nato a Firenze``, ``נולדה בחיפה``) under
``Place_of_Birth``; and 300k writes a sixth of its birthdates without a day (``January/88``), which no longer
identifies anyone -- nor does a bare year or a birthday without its year. Scoring such spans charges every scrubber
for a task the row does not mean to measure.

The rules are the user's decision of 2026-09-18, per benchmark, and read the anchored span:

- **pii-masking-300k**: every ``BUILDING`` and ``STATE`` span; the ``SECADDRESS`` unit designators and the
  ``CITY`` city names stay.
- **Privasis-Zero** (hard and vanilla): every CITY span, and every ADDRESS span that is not a postal address --
  one that carries a number (house number, postcode) next to a word -- or that came from a key the ``_address``
  suffix rule caught by accident (``ip_address``, ``date_moved_to_current_address``).
- **REDACT**: every ``Place_of_Birth`` span; its ``City``, ``Location`` and ``State`` values and every address,
  Latin or not, stay.
- **Every benchmark**: an incomplete DOB -- a month and a year (``January/88``, ``oktober 1954``, ``11/1992``), a
  bare year (``1958``), or a day and a month without the year (``February 28``).

A retired span joins the record's ``ignore_spans`` (`gold_anchor.anchor_record`), so it leaves the recall
denominator and a scrubber that masks it anyway is charged no false positive. The change class is `NON_PII`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from types import MappingProxyType

from ..pii_quality.taxonomy import Kind
from .gold_label import LABEL_KEY, SOURCE_LABEL_KEY
from .gold_prefix import VALUE_KEY
from .registry import (
    PII_MASKING_300K_VALIDATION,
    PRIVASIS_ZERO_HARD,
    PRIVASIS_ZERO_VANILLA,
    REDACT_FULL,
)

# Change class of `annotates_non_pii` in the `gold_anchor` change counts, keyed by the span's label.
NON_PII = "non_pii"

DOB_LABEL = Kind.DOB.name
CITY_LABEL = Kind.CITY.name
ADDRESS_LABEL = Kind.ADDRESS.name

# pii-masking-300k source labels whose every span is retired: the bare house number and the state (a two or three
# letter code for half of them). Its unit designators (``SECADDRESS``) and city names stay gold.
NON_PII_300K_SOURCE_LABELS = frozenset({"BUILDING", "STATE"})
# REDACT files the birthplace as the phrase that states it; the plain place names of ``City`` / ``Location`` /
# ``State`` stay.
NON_PII_REDACT_SOURCE_LABELS = frozenset({"Place_of_Birth"})
# Privasis attribute keys the ``*_address`` suffix rule maps onto ADDRESS although the value is an IP or a date.
PRIVASIS_NON_POSTAL_KEY_RE = re.compile(r"ip_address$|date")
# A postal address carries a number (house number, postcode) next to a word of at least three letters; a place
# name, an institution or a country alone does not.
DIGIT_RE = re.compile(r"\d")
WORD_RE = re.compile(r"[^\W\d_]{3,}")
# An incomplete birthdate. Month and year: a month word with a two-digit year behind a slash (``January/88``) or a
# four-digit year (``oktober 1954``, ``Feb. 1960``), or a numeric month and year either way round (``11/1992``,
# ``1992-11``). A bare year. Day and month without the year (``February 28``, ``28 February``, ``28. Feb.``).
_MONTH = r"[^\W\d_]+\.?"
# A day is 1 to 31, so an age filed under DOB (``65 now``) is not read as a day and a month.
_DAY = r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\.?"
INCOMPLETE_DOB_RE = re.compile(
    rf"{_MONTH}/\d{{2}}|{_MONTH}[ ,.-]+\d{{4}}|\d{{1,2}}[/.-]\d{{4}}|\d{{4}}[/.-]\d{{1,2}}|\d{{4}}"
    rf"|{_MONTH}\s+{_DAY}|{_DAY}\s+{_MONTH}"
)

# A benchmark rule reads `(label, value, source_label)` and says whether the span is retired.
Rule = Callable[[str, str, str], bool]


def is_postal_address(value: str, source_label: str) -> bool:
    """Whether a Privasis ADDRESS value is a postal address rather than a place name, an institution or a stray key hit."""
    if PRIVASIS_NON_POSTAL_KEY_RE.search(source_label.casefold()) is not None:
        return False
    return DIGIT_RE.search(value) is not None and WORD_RE.search(value) is not None


def is_incomplete_dob(value: str) -> bool:
    """Whether a DOB value lacks its day or its year: a month and a year, a bare year, or a day and a month."""
    return INCOMPLETE_DOB_RE.fullmatch(value.strip()) is not None


def _non_pii_300k(label: str, value: str, source_label: str) -> bool:
    return source_label in NON_PII_300K_SOURCE_LABELS


def _non_pii_privasis(label: str, value: str, source_label: str) -> bool:
    return label == CITY_LABEL or (label == ADDRESS_LABEL and not is_postal_address(value, source_label))


def _non_pii_redact(label: str, value: str, source_label: str) -> bool:
    return source_label in NON_PII_REDACT_SOURCE_LABELS


RULE_BY_BENCHMARK: Mapping[str, Rule] = MappingProxyType(
    {
        PII_MASKING_300K_VALIDATION: _non_pii_300k,
        PRIVASIS_ZERO_HARD: _non_pii_privasis,
        PRIVASIS_ZERO_VANILLA: _non_pii_privasis,
        REDACT_FULL: _non_pii_redact,
    }
)


def annotates_non_pii(span: Mapping[str, object], benchmark: str) -> bool:
    """Whether the (anchored) gold span annotates something that is not personal data under the rules above."""
    label = str(span.get(LABEL_KEY) or "")
    value = str(span.get(VALUE_KEY) or "")
    if label == DOB_LABEL and is_incomplete_dob(value):
        return True
    rule = RULE_BY_BENCHMARK.get(benchmark)
    return rule is not None and rule(label, value, str(span.get(SOURCE_LABEL_KEY) or ""))
