"""The loose and the strict rung of the regex ladder, per gold kind.

The ladder (`blind_mia.regex_ladder`) grades a string of a known kind with four nested rules; this module holds the
two hand-written ones. Every e-mail rung reads the address underneath an `[at]` / `(dot)` obfuscation
(`shapes.email_underneath`, spaces tolerated only around those tokens), as the shape rung does. `LOOSE_BY_KIND` only asks for the right
character inventory (one `@`; digits with phone
separators; no digits in a name) and is a superset of the published shape regex (`shapes.SHAPE_RE_BY_KIND`), which
is the rung above it. `STRICT_BY_KIND` asks for structure the shape regex does not: hostname labels and an
alphabetic TLD, a plausible digit count in a standard card grouping, a real calendar day, a national zip
format, a house number without a leading zero, capitalised name tokens. No checksum, no parser beyond
`datetime.strptime`, no region: the point is what a lookup table and a regex can see.

The rung asks whether a value is *written* like one of its kind, not whether it could have been *issued*. So it
does not read the ITU calling code of a phone number, the issuer prefix of a card, or the SSA area and group
ranges of an SSN: those say who could have allocated the value, which is a fact about a holder rather than about
the string, and a rewriter writing well-formed numbers outside the assigned ranges was being marked down for it. IPv4 gets the same pair
(`ipaddress` in place of a table): four dot-separated digit groups at the loose rung, a globally routable
address at the strict one, which is what tells a public address from a rewriter's stock `192.168.1.1`. IPv6 likewise:
hex groups and colons at the loose rung, a globally routable address at the strict one.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType

from ..common.dates import PARSE_DATE_FORMATS
from ..pii_quality.checks.geo import ZIP_PATTERN_BY_REGION
from .shapes import DIGIT_RE, ID_KINDS, email_underneath

Predicate = Callable[[str], bool]

TEXT_KINDS = ("PERSON_NAME", "CITY", "STREET", "ADDRESS")
_LOOSE_PHONE_DIGITS = (7, 20)
STRICT_PHONE_DIGITS = (8, 15)
_LOOSE_CARD_DIGITS = (12, 20)
STRICT_CARD_DIGITS = (13, 19)
SSN_DIGITS = 9
MAX_EMAIL_LOCAL = 64
MAX_EMAIL_LENGTH = 254
DOB_YEAR_RANGE = (1900, 2026)
# Alphanumeric length range and minimum digit count of the id kinds' content, separators removed.
ID_LENGTH_BY_KIND: Mapping[str, tuple[int, int]] = MappingProxyType(
    {
        "PASSPORT": (6, 9),
        "DRIVER_LICENSE": (5, 15),
        "TAX_ID": (8, 15),
        "ACCOUNT_NUMBER": (6, 20),
        "NATIONAL_ID": (6, 15),
        "GENERIC_ID": (4, 32),
    }
)
MIN_ID_DIGITS_BY_KIND: Mapping[str, int] = MappingProxyType(
    {"PASSPORT": 1, "DRIVER_LICENSE": 1, "TAX_ID": 1, "ACCOUNT_NUMBER": 6, "NATIONAL_ID": 4, "GENERIC_ID": 1}
)
# Token count range of the text kinds at the strict rung. A single token is a name: the benchmarks annotate first
# names and surnames as separate spans.
TOKEN_RANGE_BY_KIND: Mapping[str, tuple[int, int]] = MappingProxyType(
    {"PERSON_NAME": (1, 4), "CITY": (1, 4), "STREET": (1, 6)}
)
# Lowercase tokens a capitalised name or place may carry.
NAME_PARTICLES = frozenset(
    {
        "van", "von", "de", "der", "den", "del", "della", "di", "da", "du", "das", "dos", "la", "le", "les",
        "y", "e", "i", "bin", "ibn", "binti", "al", "el", "af", "av", "zu", "ter", "ten", "op", "of", "and",
        "the", "sur", "sous", "en", "am", "an", "im", "in", "auf", "des",
    }
)
CARD_SEPARATOR_RE = re.compile(r"[ -]")
AMEX_GROUPS = (4, 6, 5)
CARD_GROUP = 4

_ONE_AT_RE = re.compile(r"[^@\s]+@[^@\s]+")
_STRICT_EMAIL_RE = re.compile(
    r"[A-Za-z0-9_+-]+(?:\.[A-Za-z0-9_+-]+)*@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}"
)
_PHONE_EXTENSION = r"(?:\s*(?:x|ext\.?)\s*\d{1,6})?"
_LOOSE_PHONE_RE = re.compile(rf"[+\d\-. ()]+{_PHONE_EXTENSION}", re.IGNORECASE)
_PHONE_EXTENSION_RE = re.compile(rf"{_PHONE_EXTENSION}$", re.IGNORECASE)
_LOOSE_CARD_RE = re.compile(r"[\d -]+")
_LOOSE_SSN_RE = re.compile(r"[\d -]+")
# Three-two-four with a consistent separator. The SSA area/group/serial exclusions are deliberately not applied:
# looking like an SSN is enough, and whether the SSA would ever issue it is a question about the holder.
_STRICT_SSN_RE = re.compile(r"\d{3}([- ]?)\d{2}\1\d{4}")
_LOOSE_ID_RE = re.compile(r"[A-Za-z0-9 .\-/]+")
_DOUBLED_SEPARATOR_RE = re.compile(r"[ .\-/]{2}")
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")
_LOOSE_DATE_RE = re.compile(r"(?=.*\d)[\w/\-., ]+", re.UNICODE)
_ORDINAL_RE = re.compile(r"(?<=\d)(?:st|nd|rd|th)\b", re.IGNORECASE)
_STRICT_DATE_FORMATS = (
    *PARSE_DATE_FORMATS,
    "%d %b, %Y",
    "%d %B, %Y",
    "%b %d %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d %b. %Y",
    "%Y%m%d",
)
_LOOSE_ZIP_RE = re.compile(r"(?=.*\d)[A-Za-z0-9 \-]+")
_LOOSE_BUILDING_RE = re.compile(r"(?=.*\d)[A-Za-z0-9/\- ]+")
_STRICT_BUILDING_RE = re.compile(r"[1-9]\d{0,4}[A-Za-z]?(?:[/-][1-9]\d{0,3})?")
_LOOSE_PLACE_RE = re.compile(r"[^\d@/]+")
_LOOSE_NAME_RE = re.compile(r"[^\d_@/]+")
_LOOSE_ADDRESS_RE = re.compile(r"(?=.*[^\W\d_])[^@\n]+", re.UNICODE)
_WORD_TOKEN_RE = re.compile(r"[^\W\d_](?:[^\W\d_]|['\-.](?=[^\W\d_]))*\.?", re.UNICODE)
_DOUBLED_PUNCTUATION_RE = re.compile(r"[.,'\-]{2}|\s{2}")
_HOUSE_NUMBER_RE = re.compile(r"(?<!\S)\d{1,5}[A-Za-z]?(?:[/-]\d{1,4})?(?!\S)")
_LETTER_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
# One capitalised word next to the house number: `Suite 61` and `Bldg 89` are how the benchmarks annotate addresses.
MIN_ADDRESS_CAPITALISED = 1


def _digits(value: str) -> str:
    return "".join(DIGIT_RE.findall(value))


def _digit_count_in(value: str, digit_range: tuple[int, int]) -> bool:
    low, high = digit_range
    return low <= len(_digits(value)) <= high


def _loose_email(value: str) -> bool:
    address = email_underneath(value)
    return _ONE_AT_RE.fullmatch(address) is not None


def _strict_email(value: str) -> bool:
    address = email_underneath(value)
    if len(address) > MAX_EMAIL_LENGTH or _STRICT_EMAIL_RE.fullmatch(address) is None:
        return False
    return len(address.split("@", 1)[0]) <= MAX_EMAIL_LOCAL


def _loose_phone(value: str) -> bool:
    return _LOOSE_PHONE_RE.fullmatch(value) is not None and _digit_count_in(value, _LOOSE_PHONE_DIGITS)


def _strict_phone(value: str) -> bool:
    """8-15 digits before any extension, and not all zeros. The calling code is deliberately not checked: whether
    the ITU has assigned the prefix says who could issue the number, not whether it is written like one."""
    digits = _digits(_PHONE_EXTENSION_RE.sub("", value))
    return _digit_count_in(digits, STRICT_PHONE_DIGITS) and digits.lstrip("0") != ""


def _loose_card(value: str) -> bool:
    return _LOOSE_CARD_RE.fullmatch(value) is not None and _digit_count_in(value, _LOOSE_CARD_DIGITS)


def card_groups_standard(value: str) -> bool:
    """Whether the separators split the number the way cards are written: one separator kind, 4-4-4-4 with a short
    last group, or the Amex 4-6-5. An unseparated run of digits is standard by default."""
    separators = set(CARD_SEPARATOR_RE.findall(value))
    if not separators:
        return True
    if len(separators) > 1:
        return False
    sizes = tuple(len(group) for group in CARD_SEPARATOR_RE.split(value))
    if any(size == 0 for size in sizes):
        return False
    if sizes == AMEX_GROUPS:
        return True
    return all(size == CARD_GROUP for size in sizes[:-1]) and 1 <= sizes[-1] <= CARD_GROUP


def _strict_card(value: str) -> bool:
    """13-19 digits written in a standard grouping. The issuer prefix is deliberately not checked: which network
    issues a range says whether the number could exist, not whether it is shaped like a card number."""
    return _digit_count_in(_digits(value), STRICT_CARD_DIGITS) and card_groups_standard(value)


def _loose_ssn(value: str) -> bool:
    return _LOOSE_SSN_RE.fullmatch(value) is not None and len(_digits(value)) == SSN_DIGITS


def _strict_ssn(value: str) -> bool:
    return _STRICT_SSN_RE.fullmatch(value) is not None


def _loose_id(value: str) -> bool:
    return _LOOSE_ID_RE.fullmatch(value) is not None and DIGIT_RE.search(value) is not None


def _strict_id(kind: str) -> Predicate:
    low, high = ID_LENGTH_BY_KIND[kind]
    min_digits = MIN_ID_DIGITS_BY_KIND[kind]

    def predicate(value: str) -> bool:
        if _DOUBLED_SEPARATOR_RE.search(value) is not None:
            return False
        content = _NON_ALNUM_RE.sub("", value)
        return low <= len(content) <= high and len(_digits(content)) >= min_digits

    return predicate


def _loose_date(value: str) -> bool:
    return _LOOSE_DATE_RE.fullmatch(value) is not None


def _strict_date(value: str) -> bool:
    """A real calendar day in `DOB_YEAR_RANGE` under one of the project's date formats."""
    text = _ORDINAL_RE.sub("", value)
    low, high = DOB_YEAR_RANGE
    for date_format in _STRICT_DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, date_format)  # noqa: DTZ007 - a calendar day, no clock time
        except ValueError:
            continue
        return low <= parsed.year <= high
    return False


def _loose_zip(value: str) -> bool:
    return _LOOSE_ZIP_RE.fullmatch(value) is not None


def _strict_zip(value: str) -> bool:
    return any(pattern.fullmatch(value) is not None for pattern in ZIP_PATTERN_BY_REGION.values())


def _loose_building(value: str) -> bool:
    return _LOOSE_BUILDING_RE.fullmatch(value) is not None


def _strict_building(value: str) -> bool:
    return _STRICT_BUILDING_RE.fullmatch(value) is not None


def _loose_place(value: str) -> bool:
    return _LOOSE_PLACE_RE.fullmatch(value) is not None


def _loose_name(value: str) -> bool:
    return _LOOSE_NAME_RE.fullmatch(value) is not None


def _loose_address(value: str) -> bool:
    return _LOOSE_ADDRESS_RE.fullmatch(value) is not None


def _is_name_token(token: str) -> bool:
    if _WORD_TOKEN_RE.fullmatch(token) is None:
        return False
    return token[0].isupper() or token in NAME_PARTICLES


def _strict_words(kind: str) -> Predicate:
    low, high = TOKEN_RANGE_BY_KIND[kind]

    def predicate(value: str) -> bool:
        if _DOUBLED_PUNCTUATION_RE.search(value) is not None:
            return False
        tokens = value.split(" ")
        if not low <= len(tokens) <= high or not all(_is_name_token(token) for token in tokens):
            return False
        return any(token[0].isupper() for token in tokens)

    return predicate


def _strict_address(value: str) -> bool:
    if _DOUBLED_PUNCTUATION_RE.search(value) is not None or _HOUSE_NUMBER_RE.search(value) is None:
        return False
    capitalised = [word for word in _LETTER_WORD_RE.findall(value) if word[0].isupper()]
    return len(capitalised) >= MIN_ADDRESS_CAPITALISED


_LOOSE_IPV4_RE = re.compile(r"\d+(?:\.\d+){3}")


def _loose_ipv4(value: str) -> bool:
    return _LOOSE_IPV4_RE.fullmatch(value) is not None


def _strict_ipv4(value: str) -> bool:
    """A globally routable address: the private, loopback, link-local, multicast and reserved blocks fail."""
    try:
        return ipaddress.IPv4Address(value).is_global
    except ValueError:
        return False


# Hex groups joined by colons (at least two of them, `::` allowed), with an optional dotted IPv4 tail.
_LOOSE_IPV6_RE = re.compile(r"(?=(?:[^:]*:){2})[0-9A-Fa-f:]+(?:\.\d+){0,3}")


def _loose_ipv6(value: str) -> bool:
    return _LOOSE_IPV6_RE.fullmatch(value) is not None


def _strict_ipv6(value: str) -> bool:
    """A globally routable address: the documentation, link-local, unique-local and loopback blocks fail."""
    try:
        return ipaddress.IPv6Address(value).is_global
    except ValueError:
        return False


LOOSE_BY_KIND: Mapping[str, Predicate] = MappingProxyType(
    {
        "EMAIL": _loose_email,
        "PHONE": _loose_phone,
        "CREDIT_CARD": _loose_card,
        "SSN": _loose_ssn,
        **{kind: _loose_id for kind in ID_KINDS},
        "DOB": _loose_date,
        "DATE": _loose_date,
        "ZIPCODE": _loose_zip,
        "BUILDING_NUMBER": _loose_building,
        "PERSON_NAME": _loose_name,
        "CITY": _loose_place,
        "STREET": _loose_place,
        "ADDRESS": _loose_address,
        "IPV4": _loose_ipv4,
        "IPV6": _loose_ipv6,
    }
)
STRICT_BY_KIND: Mapping[str, Predicate] = MappingProxyType(
    {
        "EMAIL": _strict_email,
        "PHONE": _strict_phone,
        "CREDIT_CARD": _strict_card,
        "SSN": _strict_ssn,
        **{kind: _strict_id(kind) for kind in ID_KINDS},
        "DOB": _strict_date,
        "DATE": _strict_date,
        "ZIPCODE": _strict_zip,
        "BUILDING_NUMBER": _strict_building,
        "PERSON_NAME": _strict_words("PERSON_NAME"),
        "CITY": _strict_words("CITY"),
        "STREET": _strict_words("STREET"),
        "ADDRESS": _strict_address,
        "IPV4": _strict_ipv4,
        "IPV6": _strict_ipv6,
    }
)
SUPPORTED_KINDS = frozenset(LOOSE_BY_KIND) & frozenset(STRICT_BY_KIND)
