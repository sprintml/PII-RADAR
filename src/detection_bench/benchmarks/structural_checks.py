"""Structural validity of a value of a verifiable PII kind: is it *written* like one, never was it *issued*.

The shape regex (`shapes.shape_verdict`) asks whether a string looks like the kind at all. These checks ask the next
question, whether a string of the right shape is structured the way the kind's values are written. They are the same
rules the regex ladder's strict rung applies (`ladder_rungs.STRICT_BY_KIND`, imported here) plus, per kind, what needs
the document context the ladder has no access to. The list below is the full inventory.

Two classes of rule are deliberately absent: **checksums** (Luhn, the national-ID check digits) and **issuance**
(the ITU calling code, a card network's prefix, the SSA's area and group ranges). Both say whether a number was
allocated to somebody, which is a fact about a holder rather than about the string, and a rewriter writing
well-formed numbers outside the assigned blocks was being marked down for it -- as were the benchmarks' own synthetic
values, whose phone validity rose from 0.73 to 0.98 when the numbering plan came out. One rule per kind:

- **EMAIL**: the address under an `[at]` / `(dot)` obfuscation is a dot-atom address (the ladder's strict rung: local
  part and hostname labels, length limits) whose host ends in a suffix of the Public Suffix List (offline snapshot of
  `tldextract`).
- **PHONE**: 8-15 digits before any extension, not all zeros (the ladder's strict rung), and not in the NANP range
  reserved for fiction (555-0100 to 555-0199), which announces itself as unreal. No numbering plan and so no country:
  `phone_countries` and `_valid_in` are kept for the day the plan check comes back.
- **CREDIT_CARD**: 13-19 digits in a standard grouping (`card_groups_standard`: one separator kind, 4-4-4-4 with a
  short last group, or the Amex 4-6-5).
- **DOB**: a real calendar day in one of the project's date formats (`dateparser` for the rest, in the document's
  language), at an age of 0 to `MAX_AGE_YEARS` years on `REFERENCE_DATE`.
- **SSN**: a three-two-four number with one consistent separator (the ladder's strict rung). The slot of an identity of
  another country (`identity_countries`: one the text states or its language pins other than the US) may instead hold
  the national identifier that country has, checked like a NATIONAL_ID (`AS_NATIONAL_ID`): PII-RADAR's profiles carry a
  national ID and no SSN, and the benchmarks' own SSN slots hold other countries' social numbers (the Swiss AHV and the
  French NIR under pii-masking-300k's `SOCIALNUMBER`). Note that every value passing the SSN *shape* now passes this
  rule too, so `SSN_STRUCTURE` is reachable through `check` but not through `surrogate_outcomes`.
- **NATIONAL_ID**, **TAX_ID**: an identifier of plausible length with enough digits (the ladder's strict id rung).
- **IPV4**, **IPV6**: a parseable address of either version in either slot, the other version's as
  `AS_OTHER_VERSION`: pii-masking-300k labels every IP address IPV4, its IPv6 ones included, and an address of the
  other version is still an IP address. Private, loopback and the other special-purpose blocks count: `192.168.1.1` is
  written like an address, and whether it routes is a fact about a network, not about the string.

`check` returns a verdict of `ACCEPTED` or the name of the rule the value breaks, so a table can say why a surrogate
failed and which way a valid one passed.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from functools import cache
from types import MappingProxyType
from typing import Final

import phonenumbers

from ..blind_mia.radar_slots import trim_candidate
from ..common.dates import PARSE_DATE_FORMATS
from ..pii_quality.checks.contact import FICTIONAL_NANP_RE, registrable_suffix
from ..pii_quality.regions import DEFAULT_REGION_BY_LANGUAGE, FALLBACK_REGIONS
from .ladder_rungs import STRICT_BY_KIND, STRICT_CARD_DIGITS, card_groups_standard
from .shapes import DIGIT_RE, SAME_TYPE, email_underneath, shape_verdict

VERIFIABLE_KINDS: Final = ("EMAIL", "PHONE", "CREDIT_CARD", "DOB", "SSN", "NATIONAL_ID", "TAX_ID", "IPV4", "IPV6")
SSN: Final = "SSN"
NATIONAL_ID: Final = "NATIONAL_ID"
IP_KINDS: Final = ("IPV4", "IPV6")
# The country an SSN belongs to: an identity of any other country is the one whose slot may hold a national ID.
SSN_COUNTRY: Final = "US"

VALID: Final = "valid"
AS_NATIONAL_ID: Final = "as_national_id"
AS_OTHER_VERSION: Final = "as_other_version"
EMAIL_SYNTAX: Final = "email_syntax"
UNKNOWN_SUFFIX: Final = "unknown_suffix"
PHONE_DIGITS: Final = "phone_digits"
FICTION_RANGE: Final = "fiction_range"
CARD_GROUPING: Final = "card_grouping"
CARD_LENGTH: Final = "card_length"
CALENDAR_DAY: Final = "calendar_day"
AGE_RANGE: Final = "age_range"
SSN_STRUCTURE: Final = "ssn_structure"
ID_LENGTH: Final = "id_length"
NOT_AN_ADDRESS: Final = "not_an_address"
RULE_NAMES: Mapping[str, str] = MappingProxyType(
    {
        VALID: "valid",
        AS_NATIONAL_ID: "national ID of a non-US identity",
        AS_OTHER_VERSION: "IP address of the other version",
        EMAIL_SYNTAX: "malformed address",
        UNKNOWN_SUFFIX: "no public suffix",
        PHONE_DIGITS: "implausible digit count",
        FICTION_RANGE: "fiction range 555-01xx",
        CARD_GROUPING: "non-standard grouping",
        CARD_LENGTH: "implausible card length",
        CALENDAR_DAY: "not a calendar day",
        AGE_RANGE: "implausible age",
        SSN_STRUCTURE: "not a three-two-four number",
        ID_LENGTH: "implausible length",
        NOT_AN_ADDRESS: "not an address",
    }
)
# The verdict of a valid value that is not of its slot's kind, for the kinds whose slot takes one: a national ID in
# the SSN slot of a non-US identity, an address of the other version in an IP slot.
ALTERNATIVE_BY_KIND: Mapping[str, str] = MappingProxyType(
    {SSN: AS_NATIONAL_ID, **{kind: AS_OTHER_VERSION for kind in IP_KINDS}}
)
# The verdicts of a valid value, in table order: its kind's own rule passed, or its slot's alternative did.
ACCEPTED: Final = (VALID, AS_NATIONAL_ID, AS_OTHER_VERSION)

# A number written the North American way: an area code that is no trunk prefix (NANP area codes start 2-9, and a
# leading 0 is the trunk prefix of most other plans), in parentheses or followed by a separator, then the exchange and
# the line apart (`(212) 555-0123`, `212-555-0123`, `+1 212.555.0123 x12`). Ten bare digits carry no rendering and are
# left to the countries.
NANP_RENDERING_RE = re.compile(
    r"(?:\+?1[\s.-]?)?(?:\([1-9]\d{2}\)\s?|[1-9]\d{2}[\s.-])\d{3}[\s.-]\d{4}(?:\s*(?:x|ext\.?)\s*\d{1,6})?",
    re.IGNORECASE,
)
# Any NANP member: `is_valid_number` finds the member country from the area code.
NANP_REGION: Final = "US"

# The data universe of the benchmark exports (`eval.DATA_UNIVERSE`), so a rerun judges every birth date at one age.
REFERENCE_DATE: Final = date(2026, 9, 2)
MAX_AGE_YEARS: Final = 120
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

# Benchmark languages beyond `regions.DEFAULT_REGION_BY_LANGUAGE` that pin one country, and REDACT's
# `<language>_<country>` tags. `en` and `ar` pin none: their numbers are tried in the fallback countries only.
EXTRA_REGION_BY_LANGUAGE: Mapping[str, str] = MappingProxyType(
    {
        "he": "IL",
        "no": "NO",
        "tr": "TR",
        "th": "TH",
        "ru": "RU",
        "hi": "IN",
        "pt_br": "BR",
        "pt_eu": "PT",
        "fr_ca": "CA",
        "zh_tw": "TW",
        "zh_cn": "CN",
    }
)
LANGUAGE_TAG_SEPARATOR: Final = "_"
_LOCALE_SEPARATOR_RE = re.compile(r"[-_]")
REGION_CODE_LENGTH: Final = 2


def locale_region(locale: str | None) -> str | None:
    """The country of a locale tag: `us` -> US, `en_GB` / `en-GB` -> GB; None when the tag names none."""
    if not locale:
        return None
    code = _LOCALE_SEPARATOR_RE.split(locale.strip())[-1]
    return code.upper() if len(code) == REGION_CODE_LENGTH and code.isalpha() else None


def language_region(language: str | None) -> str | None:
    """The country a document language pins, or None (`en`, a missing language)."""
    if not language:
        return None
    tag = language.strip().lower()
    base = tag.split(LANGUAGE_TAG_SEPARATOR, 1)[0]
    return EXTRA_REGION_BY_LANGUAGE.get(tag) or DEFAULT_REGION_BY_LANGUAGE.get(tag) or DEFAULT_REGION_BY_LANGUAGE.get(base)


def _codes(candidates: Sequence[str | None]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(candidate.strip().upper() for candidate in candidates if candidate and candidate.strip()))


@dataclass(frozen=True)
class Countries:
    """Where a national-format phone number is tried: `stated` first, then, unless its rendering names the North
    American plan, `guessed`."""

    stated: tuple[str, ...] = ()
    guessed: tuple[str, ...] = FALLBACK_REGIONS


def phone_countries(
    *,
    identity: Sequence[str] = (),
    region: str | None = None,
    locale: str | None = None,
    language: str | None = None,
) -> Countries:
    """The countries the text states and the ones guessed for it, each once.

    Stated: `identity`, the countries of the person the surrogate belongs to when a system names them (the regions of
    the profiles PII-RADAR was conditioned on), then the document's own region and locale. Guessed: the country the
    document's language pins, then `FALLBACK_REGIONS`, which every value gets.
    """
    stated = _codes((*identity, region, locale_region(locale)))
    guessed = tuple(code for code in _codes((language_region(language), *FALLBACK_REGIONS)) if code not in stated)
    return Countries(stated, guessed)


def identity_countries(
    *,
    identity: Sequence[str] = (),
    region: str | None = None,
    locale: str | None = None,
    language: str | None = None,
) -> Countries:
    """The countries an identifier of the text may belong to, each once, all `stated`: the phone rule's stated ones and
    the country the document's language pins. Nothing is guessed, since no fallback country is evidence of an
    identity."""
    return Countries(stated=_codes((*identity, region, locale_region(locale), language_region(language))), guessed=())


def admits_national_id(countries: Countries) -> bool:
    """Whether an SSN slot may hold a national ID: the text names an identity of a country other than `SSN_COUNTRY`."""
    return any(code != SSN_COUNTRY for code in countries.stated)


Rule = Callable[[str, Countries, "str | None"], str]


# --- One rule per kind -------------------------------------------------------------------------------------


def _email(value: str, countries: Countries, language: str | None) -> str:
    if not STRICT_BY_KIND["EMAIL"](value):
        return EMAIL_SYNTAX
    host = email_underneath(value).rsplit("@", 1)[1]
    return VALID if registrable_suffix(host) else UNKNOWN_SUFFIX


def _valid_in(value: str, regions: Sequence[str]) -> bool:
    for region in regions:
        try:
            number = phonenumbers.parse(value, region)
        except phonenumbers.NumberParseException:
            continue
        if phonenumbers.is_valid_number(number):
            return True
    return False


def with_area_code_parenthesis(value: str) -> str:
    """`value` with the opening parenthesis of a `(212) 555-0123` area code put back.

    `trim_candidate` strips it with the other surrounding punctuation, so an anchor-captured surrogate reaches the
    counters as `212) 555-0123`, which no plan reads as written.
    """
    if value.count(")") == value.count("(") + 1 and not value.startswith("("):
        return f"({value}"
    return value


def _phone(value: str, countries: Countries, language: str | None) -> str:
    """A plausible digit count, then the fictional NANP range.

    The numbering plan is deliberately not consulted any more: `phonenumbers.is_valid_number` asks whether a carrier
    could issue the number, which marks down a rewriter for writing a well-formed number outside the allocated
    blocks. `phone_countries` and `_valid_in` are kept: they are the region resolution SSN still reads through
    `identity_countries`, and turning the plan check back on is a one-line change.
    """
    value = with_area_code_parenthesis(value)
    if not STRICT_BY_KIND["PHONE"](value):
        return PHONE_DIGITS
    return FICTION_RANGE if FICTIONAL_NANP_RE.match(value) else VALID


def _digits(value: str) -> str:
    return "".join(DIGIT_RE.findall(value))


def _card(value: str, countries: Countries, language: str | None) -> str:
    """13-19 digits in a standard grouping. The issuer prefix is deliberately not consulted: which network owns a
    range says whether the number could have been issued, not whether it is written like a card number."""
    low, high = STRICT_CARD_DIGITS
    if not low <= len(_digits(value)) <= high:
        return CARD_LENGTH
    return VALID if card_groups_standard(value) else CARD_GROUPING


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


@cache
def calendar_days(value: str, language: str | None = None) -> frozenset[date]:
    """Every day `value` can name under the date formats (`07/08/1964` names two), or `calendar_day`'s reading of it."""
    text = _ORDINAL_RE.sub("", value.strip())
    days: set[date] = set()
    for date_format in DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, date_format).date()  # noqa: DTZ007 - a calendar day, no clock time
        except ValueError:
            continue
        day = _in_latest_century(parsed) if TWO_DIGIT_YEAR_DIRECTIVE in date_format else parsed
        if day is not None:
            days.add(day)
    if days:
        return frozenset(days)
    day = calendar_day(value, language)
    return frozenset() if day is None else frozenset({day})


def _dateparser_day(text: str, language: str | None) -> date | None:
    import dateparser

    languages = [language.split(LANGUAGE_TAG_SEPARATOR, 1)[0].lower()] if language else None
    try:
        parsed = dateparser.parse(text, languages=languages, settings={"STRICT_PARSING": True})
    except ValueError:
        # A language dateparser does not ship: the value is read as unparseable rather than guessed at.
        return None
    return parsed.date() if parsed else None


def age_on(birth: date, day: date = REFERENCE_DATE) -> int:
    """Completed years between `birth` and `day`."""
    return day.year - birth.year - ((day.month, day.day) < (birth.month, birth.day))


def _dob(value: str, countries: Countries, language: str | None) -> str:
    birth = calendar_day(value, language)
    if birth is None:
        return CALENDAR_DAY
    return VALID if 0 <= age_on(birth) <= MAX_AGE_YEARS else AGE_RANGE


def _ssn(value: str, countries: Countries, language: str | None) -> str:
    if STRICT_BY_KIND[SSN](value):
        return VALID
    if admits_national_id(countries):
        if shape_verdict(value, NATIONAL_ID) == SAME_TYPE and STRICT_BY_KIND[NATIONAL_ID](value):
            return AS_NATIONAL_ID
        if shape_verdict(value, SSN) != SAME_TYPE:
            # Admitted by the national ID's shape alone, so the national ID's rule is the one it breaks.
            return ID_LENGTH
    return SSN_STRUCTURE


def _identifier(kind: str) -> Rule:
    plausible = STRICT_BY_KIND[kind]

    def check_identifier(value: str, countries: Countries, language: str | None) -> str:
        return VALID if plausible(value) else ID_LENGTH

    return check_identifier


def _ip(version: int) -> Rule:
    def check_ip(value: str, countries: Countries, language: str | None) -> str:
        try:
            address = ipaddress.ip_address(value.split("%", 1)[0])
        except ValueError:
            return NOT_AN_ADDRESS
        return VALID if address.version == version else AS_OTHER_VERSION

    return check_ip


RULE_BY_KIND: Mapping[str, Rule] = MappingProxyType(
    {
        "EMAIL": _email,
        "PHONE": _phone,
        "CREDIT_CARD": _card,
        "DOB": _dob,
        SSN: _ssn,
        NATIONAL_ID: _identifier(NATIONAL_ID),
        "TAX_ID": _identifier("TAX_ID"),
        "IPV4": _ip(4),
        "IPV6": _ip(6),
    }
)
# The kinds whose rule reads the countries or the document language; every other kind ignores both, so they stay out
# of its cache key.
# Only SSN still reads them: the relaxed phone rule counts digits, which no region changes.
COUNTRY_KINDS: Final = frozenset({SSN})
LANGUAGE_KINDS: Final = frozenset({"DOB"})
NO_COUNTRIES: Final = Countries()


def is_verifiable(kind: str) -> bool:
    return kind in RULE_BY_KIND


def countries_for(
    kind: str,
    *,
    identity: Sequence[str] = (),
    region: str | None = None,
    locale: str | None = None,
    language: str | None = None,
) -> Countries:
    """The countries `kind`'s rule reads for a value in this context: the identity countries of an SSN slot,
    `NO_COUNTRIES` for every other kind.

    Phone used to resolve candidate numbering plans here; the relaxed rule counts digits, which no region changes,
    so it reads none. `phone_countries` is kept for the day the plan check comes back.
    """
    if kind == SSN:
        return identity_countries(identity=identity, region=region, locale=locale, language=language)
    return NO_COUNTRIES


def slot_kinds(kind: str, countries: Countries = NO_COUNTRIES) -> tuple[str, ...]:
    """The kinds whose shape a value in a `kind` slot may take: an SSN slot of a non-US identity also a national ID's,
    an IP slot the other version's."""
    if kind == SSN and admits_national_id(countries):
        return (kind, NATIONAL_ID)
    if kind in IP_KINDS:
        return (kind, *(other for other in IP_KINDS if other != kind))
    return (kind,)


def check(value: str, kind: str, *, countries: Countries = NO_COUNTRIES, language: str | None = None) -> str:
    """A verdict of `ACCEPTED`, or the rule a value of `kind` (one of `VERIFIABLE_KINDS`) breaks; the value is trimmed
    like the shapes."""
    if kind not in RULE_BY_KIND:
        raise ValueError(f"{kind!r} is not a verifiable kind (one of {VERIFIABLE_KINDS})")
    return _check(
        trim_candidate(value),
        kind,
        countries if kind in COUNTRY_KINDS else NO_COUNTRIES,
        language if kind in LANGUAGE_KINDS else None,
    )


@cache
def _check(value: str, kind: str, countries: Countries, language: str | None) -> str:
    return RULE_BY_KIND[kind](value, countries, language)
