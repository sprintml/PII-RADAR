"""Structural checks of surrogate values (trimmed: the calendar-day reader and the phone helpers).

Trimmed copy for regen_train's `src/edit_regen/datagen`: only `calendar_day` (with `REFERENCE_DATE`),
`with_area_code_parenthesis` and `NANP_REGION`, and what they use, are kept, verbatim, from pii_masker's
`src/benchmarks/structural_checks.py` (commit 0cecc09), for the trimmed `persons` and `regen_conditioning`. The checks
themselves are scrubber-benchmark code and are not ported.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from functools import cache
from typing import Final

from ..common.dates import PARSE_DATE_FORMATS

# Any NANP member: `is_valid_number` finds the member country from the area code.
NANP_REGION: Final = "US"

# The data universe of the benchmark exports (`eval.DATA_UNIVERSE`), so a rerun judges every birth date at one age.
REFERENCE_DATE: Final = date(2026, 9, 2)
CENTURY_YEARS: Final = 100
TWO_DIGIT_YEAR_DIRECTIVE: Final = "%y"
DATE_FORMATS: Final = (
    *PARSE_DATE_FORMATS,
    "%d.%m.%y",
    "%d-%m-%y",
    "%d %b, %Y",
    "%d %B, %Y",
    "%b %d %Y",
    "%b. %d, %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d %b. %Y",
    "%Y%m%d",
)
_ORDINAL_RE = re.compile(r"(?<=\d)(?:st|nd|rd|th)\b", re.IGNORECASE)
_FOUR_DIGIT_RE = re.compile(r"\d{4}")

LANGUAGE_TAG_SEPARATOR: Final = "_"


def with_area_code_parenthesis(value: str) -> str:
    """`value` with the opening parenthesis of a `(212) 555-0123` area code put back.

    `trim_candidate` strips it with the other surrounding punctuation, so an anchor-captured surrogate reaches the
    counters as `212) 555-0123`, which no plan reads as written.
    """
    if value.count(")") == value.count("(") + 1 and not value.startswith("("):
        return f"({value}"
    return value


def _in_latest_century(parsed: date) -> date | None:
    """`parsed` with its two-digit year moved to the latest century that does not put it after `REFERENCE_DATE`."""
    century = REFERENCE_DATE.year - REFERENCE_DATE.year % CENTURY_YEARS
    for year in (century + parsed.year % CENTURY_YEARS, century - CENTURY_YEARS + parsed.year % CENTURY_YEARS):
        try:
            candidate = parsed.replace(year=year)
        except ValueError:
            # 29 February of a two-digit year that is a leap year in one century only.
            continue
        if candidate <= REFERENCE_DATE:
            return candidate
    return None


@cache
def calendar_day(value: str, language: str | None = None) -> date | None:
    """The day `value` names under the first date format that parses it, else `dateparser`'s strict reading.

    A two-digit year (`29.07.64`) is read as the latest year ending in those digits that is not after `REFERENCE_DATE`,
    the reading a birth date needs (`%y` alone would make it 2064).
    """
    text = _ORDINAL_RE.sub("", value.strip())
    for date_format in DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, date_format).date()  # noqa: DTZ007 - a calendar day, no clock time
        except ValueError:
            continue
        return _in_latest_century(parsed) if TWO_DIGIT_YEAR_DIRECTIVE in date_format else parsed
    parsed = _dateparser_day(text, language)
    if parsed is not None and parsed > REFERENCE_DATE and _FOUR_DIGIT_RE.search(text) is None:
        return _in_latest_century(parsed)
    return parsed


def _dateparser_day(text: str, language: str | None) -> date | None:
    import dateparser

    languages = [language.split(LANGUAGE_TAG_SEPARATOR, 1)[0].lower()] if language else None
    try:
        parsed = dateparser.parse(text, languages=languages, settings={"STRICT_PARSING": True})
    except ValueError:
        # A language dateparser does not ship: the value is read as unparseable rather than guessed at.
        return None
    return parsed.date() if parsed else None
