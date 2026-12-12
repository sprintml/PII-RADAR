# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from functools import cache
from types import MappingProxyType
from typing import Final
from ..blind_mia.regen_slots import trim_candidate
from ..common.dates import PARSE_DATE_FORMATS
from ..pii_quality.checks.contact import FICTIONAL_NANP_RE, registrable_suffix
from ..pii_quality.regions import DEFAULT_REGION_BY_LANGUAGE, FALLBACK_REGIONS
from .ladder_rungs import STRICT_BY_KIND, STRICT_CARD_DIGITS, card_groups_standard
from .shapes import DIGIT_RE, SAME_TYPE, email_underneath, shape_verdict
VERIFIABLE_KINDS: Final = ('EMAIL', 'PHONE', 'CREDIT_CARD', 'DOB', 'SSN', 'NATIONAL_ID', 'TAX_ID', 'IPV4', 'IPV6')
SSN: Final = 'SSN'
NATIONAL_ID: Final = 'NATIONAL_ID'
IP_KINDS: Final = ('IPV4', 'IPV6')
SSN_COUNTRY: Final = 'US'
VALID: Final = 'valid'
AS_NATIONAL_ID: Final = 'as_national_id'
AS_OTHER_VERSION: Final = 'as_other_version'
EMAIL_SYNTAX: Final = 'email_syntax'
UNKNOWN_SUFFIX: Final = 'unknown_suffix'
PHONE_DIGITS: Final = 'phone_digits'
FICTION_RANGE: Final = 'fiction_range'
CARD_GROUPING: Final = 'card_grouping'
CARD_LENGTH: Final = 'card_length'
CALENDAR_DAY: Final = 'calendar_day'
AGE_RANGE: Final = 'age_range'
SSN_STRUCTURE: Final = 'ssn_structure'
ID_LENGTH: Final = 'id_length'
NOT_AN_ADDRESS: Final = 'not_an_address'
NOT_PUBLIC: Final = 'not_public'
ACCEPTED: Final = (VALID, AS_NATIONAL_ID, AS_OTHER_VERSION)
NANP_REGION: Final = 'US'
REFERENCE_DATE: Final = date(2026, 9, 2)
MAX_AGE_YEARS: Final = 120
CENTURY_YEARS: Final = 100
TWO_DIGIT_YEAR_DIRECTIVE: Final = '%y'
DATE_FORMATS: Final = (*PARSE_DATE_FORMATS, '%d.%m.%y', '%d-%m-%y', '%d %b, %Y', '%d %B, %Y', '%b %d %Y', '%b. %d, %Y', '%d-%b-%Y', '%d-%B-%Y', '%d %b. %Y', '%Y%m%d')
_ORDINAL_RE = re.compile('(?<=\\d)(?:st|nd|rd|th)\\b', re.IGNORECASE)
_FOUR_DIGIT_RE = re.compile('\\d{4}')
EXTRA_REGION_BY_LANGUAGE: Mapping[str, str] = MappingProxyType({'he': 'IL', 'no': 'NO', 'tr': 'TR', 'th': 'TH', 'ru': 'RU', 'hi': 'IN', 'pt_br': 'BR', 'pt_eu': 'PT', 'fr_ca': 'CA', 'zh_tw': 'TW', 'zh_cn': 'CN'})
LANGUAGE_TAG_SEPARATOR: Final = '_'
_LOCALE_SEPARATOR_RE = re.compile('[-_]')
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
    return tuple(dict.fromkeys((candidate.strip().upper() for candidate in candidates if candidate and candidate.strip())))

@dataclass(frozen=True)
class Countries:
    """Where a national-format phone number is tried: `stated` first, then, unless its rendering names the North
    American plan, `guessed`."""
    stated: tuple[str, ...] = ()
    guessed: tuple[str, ...] = FALLBACK_REGIONS

def identity_countries(*, identity: Sequence[str]=(), region: str | None=None, locale: str | None=None, language: str | None=None) -> Countries:
    """The countries an identifier of the text may belong to, each once, all `stated`: the phone rule's stated ones and
    the country the document's language pins. Nothing is guessed, since no fallback country is evidence of an
    identity."""
    return Countries(stated=_codes((*identity, region, locale_region(locale), language_region(language))), guessed=())

def admits_national_id(countries: Countries) -> bool:
    """Whether an SSN slot may hold a national ID: the text names an identity of a country other than `SSN_COUNTRY`."""
    return any((code != SSN_COUNTRY for code in countries.stated))

def _email(value: str, countries: Countries, language: str | None) -> str:
    if not STRICT_BY_KIND['EMAIL'](value):
        return EMAIL_SYNTAX
    host = email_underneath(value).rsplit('@', 1)[1]
    return VALID if registrable_suffix(host) else UNKNOWN_SUFFIX

def with_area_code_parenthesis(value: str) -> str:
    """`value` with the opening parenthesis of a `(212) 555-0123` area code put back.

    `trim_candidate` strips it with the other surrounding punctuation, so an anchor-captured surrogate reaches the
    counters as `212) 555-0123`, which no plan reads as written.
    """
    if value.count(')') == value.count('(') + 1 and (not value.startswith('(')):
        return f'({value}'
    return value

def _phone(value: str, countries: Countries, language: str | None) -> str:
    """A plausible digit count, then the fictional NANP range.

    The numbering plan is deliberately not consulted any more: `phonenumbers.is_valid_number` asks whether a carrier
    could issue the number, which marks down a rewriter for writing a well-formed number outside the allocated
    blocks. `phone_countries` and `_valid_in` are kept: they are the region resolution SSN still reads through
    `identity_countries`, and turning the plan check back on is a one-line change.
    """
    value = with_area_code_parenthesis(value)
    if not STRICT_BY_KIND['PHONE'](value):
        return PHONE_DIGITS
    return FICTION_RANGE if FICTIONAL_NANP_RE.match(value) else VALID

def _digits(value: str) -> str:
    return ''.join(DIGIT_RE.findall(value))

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
            continue
        if candidate <= REFERENCE_DATE:
            return candidate
    return None

@cache
def calendar_day(value: str, language: str | None=None) -> date | None:
    """The day `value` names under the first date format that parses it, else `dateparser`'s strict reading.

    A two-digit year (`29.07.64`) is read as the latest year ending in those digits that is not after `REFERENCE_DATE`,
    the reading a birth date needs (`%y` alone would make it 2064).
    """
    text = _ORDINAL_RE.sub('', value.strip())
    for date_format in DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, date_format).date()
        except ValueError:
            continue
        return _in_latest_century(parsed) if TWO_DIGIT_YEAR_DIRECTIVE in date_format else parsed
    parsed = _dateparser_day(text, language)
    if parsed is not None and parsed > REFERENCE_DATE and (_FOUR_DIGIT_RE.search(text) is None):
        return _in_latest_century(parsed)
    return parsed

@cache
def calendar_days(value: str, language: str | None=None) -> frozenset[date]:
    """Every day `value` can name under the date formats (`07/08/1964` names two), or `calendar_day`'s reading of it."""
    text = _ORDINAL_RE.sub('', value.strip())
    days: set[date] = set()
    for date_format in DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, date_format).date()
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
        parsed = dateparser.parse(text, languages=languages, settings={'STRICT_PARSING': True})
    except ValueError:
        return None
    return parsed.date() if parsed else None

def age_on(birth: date, day: date=REFERENCE_DATE) -> int:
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
            address = ipaddress.ip_address(value.split('%', 1)[0])
        except ValueError:
            return NOT_AN_ADDRESS
        if not address.is_global:
            return NOT_PUBLIC
        return VALID if address.version == version else AS_OTHER_VERSION
    return check_ip
RULE_BY_KIND: Mapping[str, Rule] = MappingProxyType({'EMAIL': _email, 'PHONE': _phone, 'CREDIT_CARD': _card, 'DOB': _dob, SSN: _ssn, NATIONAL_ID: _identifier(NATIONAL_ID), 'TAX_ID': _identifier('TAX_ID'), 'IPV4': _ip(4), 'IPV6': _ip(6)})
COUNTRY_KINDS: Final = frozenset({SSN})
LANGUAGE_KINDS: Final = frozenset({'DOB'})
NO_COUNTRIES: Final = Countries()

def countries_for(kind: str, *, identity: Sequence[str]=(), region: str | None=None, locale: str | None=None, language: str | None=None) -> Countries:
    """The countries `kind`'s rule reads for a value in this context: the identity countries of an SSN slot,
    `NO_COUNTRIES` for every other kind.

    Phone used to resolve candidate numbering plans here; the relaxed rule counts digits, which no region changes,
    so it reads none. `phone_countries` is kept for the day the plan check comes back.
    """
    if kind == SSN:
        return identity_countries(identity=identity, region=region, locale=locale, language=language)
    return NO_COUNTRIES

def slot_kinds(kind: str, countries: Countries=NO_COUNTRIES) -> tuple[str, ...]:
    """The kinds whose shape a value in a `kind` slot may take: an SSN slot of a non-US identity also a national ID's,
    an IP slot the other version's."""
    if kind == SSN and admits_national_id(countries):
        return (kind, NATIONAL_ID)
    if kind in IP_KINDS:
        return (kind, *(other for other in IP_KINDS if other != kind))
    return (kind,)

def check(value: str, kind: str, *, countries: Countries=NO_COUNTRIES, language: str | None=None) -> str:
    """A verdict of `ACCEPTED`, or the rule a value of `kind` (one of `VERIFIABLE_KINDS`) breaks; the value is trimmed
    like the shapes."""
    if kind not in RULE_BY_KIND:
        raise ValueError(f'{kind!r} is not a verifiable kind (one of {VERIFIABLE_KINDS})')
    return _check(trim_candidate(value), kind, countries if kind in COUNTRY_KINDS else NO_COUNTRIES, language if kind in LANGUAGE_KINDS else None)

@cache
def _check(value: str, kind: str, countries: Countries, language: str | None) -> str:
    return RULE_BY_KIND[kind](value, countries, language)
