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

PARSE_FORMATS = PARSE_DATE_FORMATS

MAX_HUMAN_AGE_YEARS = 120
EARLIEST_PLAUSIBLE_DATE = date(1900, 1, 1)
MAX_FUTURE_DATE_YEARS = 10
# Narrative dates drift relative to the document date, so up to a year of disagreement is noise.
MAX_DOB_AGE_DRIFT_YEARS = 1

# Formats with day and month swapped; a value parsing under both is recorded as ambiguous.
AMBIGUOUS_FORMAT_PAIRS = (("%d/%m/%Y", "%m/%d/%Y"), ("%d-%m-%Y", "%m-%d-%Y"), ("%d.%m.%Y", "%m.%d.%Y"))


def _parse(text: str, language: str | None) -> tuple[date | None, str | None]:
    """Return the parsed date and the format that matched, trying strptime before dateparser."""
    for fmt in PARSE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date(), fmt
        except ValueError:
            continue
    import dateparser

    languages = [language] if language else None
    parsed = dateparser.parse(text, languages=languages, settings={"STRICT_PARSING": True})
    return (parsed.date() if parsed else None), None


def _is_ambiguous(text: str, matched: str | None) -> bool:
    if matched is None:
        return False
    for left, right in AMBIGUOUS_FORMAT_PAIRS:
        other = right if matched == left else left if matched == right else None
        if other is None:
            continue
        try:
            datetime.strptime(text, other)
        except ValueError:
            continue
        return True
    return False


def _years_between(earlier: date, later: date) -> int:
    return later.year - earlier.year - ((later.month, later.day) < (earlier.month, earlier.day))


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
        CheckResult(
            "date_parse",
            Status.VALID,
            evidence={"format": matched} if matched else {"parser": "dateparser"},
        ),
        CheckResult("calendar_valid", Status.VALID),
    ]
    if _is_ambiguous(text, matched):
        checks.append(CheckResult("ambiguous_dmy", Status.VALID, "day and month both <= 12"))

    today = context.reference_date
    if context.kind is Kind.DOB:
        age = _years_between(parsed, today)
        if not 0 <= age <= MAX_HUMAN_AGE_YEARS:
            checks.append(CheckResult("plausible_range", Status.INVALID, f"implies age {age}"))
            return checks
        checks.append(CheckResult("plausible_range", Status.VALID, evidence={"implied_age": str(age)}))
        agreement = _dob_age_agreement(age, context)
        if agreement is not None:
            checks.append(agreement)
    else:
        latest = date(today.year + MAX_FUTURE_DATE_YEARS, today.month, today.day)
        if not EARLIEST_PLAUSIBLE_DATE <= parsed <= latest:
            checks.append(CheckResult("plausible_range", Status.SUSPECT, f"outside {EARLIEST_PLAUSIBLE_DATE}..{latest}"))
        else:
            checks.append(CheckResult("plausible_range", Status.VALID))
    return checks


def _dob_age_agreement(implied_age: int, context: ValueContext) -> CheckResult | None:
    """Cross-field check against any AGE on the record; None rather than UNCHECKED when there is none."""
    stated = [v for v in context.siblings(Kind.AGE) if v.strip().isdigit()]
    if not stated:
        return None
    drifts = [abs(implied_age - int(v.strip())) for v in stated]
    if min(drifts) <= MAX_DOB_AGE_DRIFT_YEARS:
        return CheckResult("dob_age_consistent", Status.VALID)
    return CheckResult(
        "dob_age_consistent",
        Status.SUSPECT,
        f"birthdate implies {implied_age}, record states {stated[0]}",
        {"implied_age": str(implied_age), "stated_age": stated[0]},
    )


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
        checks.append(CheckResult("card_expiry_range", Status.SUSPECT, f"expired in {year}"))
    elif year > reference_year + MAX_CARD_VALIDITY_YEARS:
        checks.append(CheckResult("card_expiry_range", Status.INVALID, f"expires in {year}"))
    else:
        checks.append(CheckResult("card_expiry_range", Status.VALID))
    return checks


@register(Kind.AGE)
def check_age(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    if not AGE_RE.fullmatch(text):
        return [CheckResult("age_format", Status.INVALID, "not a plain number")]
    age = int(text)
    if not 0 < age <= MAX_AGE_VALUE:
        return [CheckResult("age_format", Status.VALID), CheckResult("age_range", Status.INVALID, text)]
    return [CheckResult("age_format", Status.VALID), CheckResult("age_range", Status.VALID)]
