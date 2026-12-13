"""Date, birthdate and age checks; `strptime` is the fast path and `dateparser` runs only on a miss."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date, datetime

from ...common.dates import PARSE_DATE_FORMATS
from ...common.value_patterns import AGE_RE, MAX_AGE_VALUE, normalize_text

from ..registry import register
from ..taxonomy import Kind
from ..verdict import CheckResult, Status, ValueContext

MAX_HUMAN_AGE_YEARS = 120
EARLIEST_PLAUSIBLE_DATE = date(1900, 1, 1)
MAX_FUTURE_DATE_YEARS = 10
# Narrative dates drift relative to the document date, so up to a year of disagreement is noise.
MAX_DOB_AGE_DRIFT_YEARS = 1

# Formats with day and month swapped; a value parsing under both is recorded as ambiguous.
AMBIGUOUS_FORMAT_PAIRS = (("%d/%m/%Y", "%m/%d/%Y"), ("%d-%m-%Y", "%m-%d-%Y"), ("%d.%m.%Y", "%m.%d.%Y"))


def _parse(text: str, language: str | None) -> tuple[date | None, str | None]:
    """Return the parsed date and the format that matched, trying strptime before dateparser."""
    for fmt in PARSE_DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date(), fmt
        except ValueError:
            continue
    import dateparser

    languages = [language] if language else None
    parsed = dateparser.parse(text, languages=languages, settings={"STRICT_PARSING": True})
    return (parsed.date() if parsed else None), None


def _is_ambiguous(text: str, matched: str | None) -> bool:
    """Whether the value also parses with day and month swapped."""
    for left, right in AMBIGUOUS_FORMAT_PAIRS:
        other = {left: right, right: left}.get(matched)
        if other is None:
            continue
        try:
            datetime.strptime(text, other)
        except ValueError:
            continue
        return True
    return False


def _calendar_check(text: str) -> CheckResult | None:
    """INVALID for a date that does not exist (`31/02/1990`), None for anything else."""
    for separator in ("/", "-", "."):
        parts = text.split(separator)
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            continue
        first, second, third = (int(part) for part in parts)
        if third > 31:
            # Year last: `D/M/Y` and `M/D/Y` are indistinguishable, so either reading acquits.
            year, orders = third, ((first, second), (second, first))
        else:
            # Year first: `Y-M-D` is unambiguous, so the swapped reading must not be retried.
            year, orders = first, ((third, second),)
        for day, month in orders:
            try:
                date(year, month, day)
            except ValueError:
                continue
            return None
        return CheckResult("calendar_valid", Status.INVALID, f"no such date: {text}")
    return None


@register(Kind.DATE, Kind.DOB)
def check_date(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    impossible = _calendar_check(text)
    if impossible is not None:
        return [impossible]

    parsed, matched = _parse(text, context.language)
    if parsed is None:
        return [CheckResult("date_parse", Status.INVALID, "no recognized date format")]
    checks = [
        CheckResult("date_parse", Status.VALID, evidence={"format": matched} if matched else {"parser": "dateparser"}),
        CheckResult("calendar_valid", Status.VALID),
    ]
    if _is_ambiguous(text, matched):
        checks.append(CheckResult("ambiguous_dmy", Status.VALID, "day and month both <= 12"))

    today = context.reference_date
    if context.kind is not Kind.DOB:
        latest = date(today.year + MAX_FUTURE_DATE_YEARS, today.month, today.day)
        if EARLIEST_PLAUSIBLE_DATE <= parsed <= latest:
            return [*checks, CheckResult("plausible_range", Status.VALID)]
        detail = f"outside {EARLIEST_PLAUSIBLE_DATE}..{latest}"
        return [*checks, CheckResult("plausible_range", Status.SUSPECT, detail)]
    age = today.year - parsed.year - ((today.month, today.day) < (parsed.month, parsed.day))
    if not 0 <= age <= MAX_HUMAN_AGE_YEARS:
        return [*checks, CheckResult("plausible_range", Status.INVALID, f"implies age {age}")]
    checks.append(CheckResult("plausible_range", Status.VALID, evidence={"implied_age": str(age)}))
    # Cross-checked against any AGE on the record; omitted rather than UNCHECKED when there is none.
    stated = [v for v in context.siblings(Kind.AGE) if v.strip().isdigit()]
    if stated and min(abs(age - int(v.strip())) for v in stated) <= MAX_DOB_AGE_DRIFT_YEARS:
        checks.append(CheckResult("dob_age_consistent", Status.VALID))
    elif stated:
        detail = f"birthdate implies {age}, record states {stated[0]}"
        evidence = {"implied_age": str(age), "stated_age": stated[0]}
        checks.append(CheckResult("dob_age_consistent", Status.SUSPECT, detail, evidence))
    return checks


CARD_EXPIRY_RE = re.compile(r"(0[1-9]|1[0-2])\s*[/-]\s*(\d{2}|\d{4})")
# Cards are issued for at most about a decade, so a far-future expiry is as wrong as a past one.
MAX_CARD_VALIDITY_YEARS = 15


@register(Kind.CARD_EXPIRY)
def check_card_expiry(value: str, context: ValueContext) -> Sequence[CheckResult]:
    """A card expiry is `MM/YY` or `MM/YYYY`, not a calendar date."""
    text = normalize_text(value).strip()
    match = CARD_EXPIRY_RE.fullmatch(text)
    if match is None:
        return [CheckResult("card_expiry_format", Status.INVALID, "not MM/YY or MM/YYYY")]
    month, year_text = int(match.group(1)), match.group(2)
    year = int(year_text) if len(year_text) == 4 else 2000 + int(year_text)
    checks = [CheckResult("card_expiry_format", Status.VALID, evidence={"month": str(month), "year": str(year)})]
    reference_year = context.reference_date.year
    if year < reference_year:
        return [*checks, CheckResult("card_expiry_range", Status.SUSPECT, f"expired in {year}")]
    if year > reference_year + MAX_CARD_VALIDITY_YEARS:
        return [*checks, CheckResult("card_expiry_range", Status.INVALID, f"expires in {year}")]
    return [*checks, CheckResult("card_expiry_range", Status.VALID)]


@register(Kind.AGE)
def check_age(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    if not AGE_RE.fullmatch(text):
        return [CheckResult("age_format", Status.INVALID, "not a plain number")]
    in_range = 0 < int(text) <= MAX_AGE_VALUE
    age_range = CheckResult("age_range", Status.VALID) if in_range else CheckResult("age_range", Status.INVALID, text)
    return [CheckResult("age_format", Status.VALID), age_range]
