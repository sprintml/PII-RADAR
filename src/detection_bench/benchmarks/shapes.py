"""Shape checks for regenerated values: does a surrogate look like the gold kind, and what does it look like instead.

The story-corpus audit (`blind_mia.radar_slots.plausible`) knows five fields. The benchmarks carry ~40 gold
kinds, so this table extends the same idea per `Kind`: a full-match regex plus a cheap bound, with kinds that
have no usable shape (organisations, occupations, free text) reported as `unchecked` rather than guessed.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Mapping
from types import MappingProxyType

from ..blind_mia.radar_slots import (
    MAX_CANDIDATE_LENGTH,
    MAX_NAME_WORDS,
    PLAUSIBLE_RE_BY_FIELD,
    trim_candidate,
)
from ..common.value_patterns import (
    CREDITCARD_DIGIT_RANGE,
    IDENTIFIER_RE,
    MAX_AGE_VALUE,
    MAX_PHONE_DIGITS,
    MIN_PHONE_DIGITS,
    ZIPCODE_RE,
)
from ..pii_quality.checks.contact import AT_TOKEN_RE, DOT_TOKEN_RE, SPACED_SEPARATOR_RE
from ..pii_quality.checks.network import MAC_CISCO_RE, MAC_COLON_RE

SAME_TYPE = "same_type"
OTHER_SHAPE = "other_shape"
UNCHECKED = "unchecked"
SHAPE_VERDICTS = (SAME_TYPE, OTHER_SHAPE, UNCHECKED)
# `looks_like` result when no kind's shape matches.
NO_KIND = "NONE"

MAX_PLACE_WORDS = 8
MIN_ID_DIGITS = 2
IBAN_LENGTH_RANGE = (15, 34)
MIN_ZIPCODE_LENGTH = 3

DIGIT_RE = re.compile(r"\d")
# The story audit's phone pattern plus Faker-style extensions (`555-1234x567`, `ext. 12`), common in SPY's gold
# values and the surrogates alike; the audit's word-boundary lookarounds are moot under `fullmatch`. The RFC3966
# `tel:` prefix is accepted for the same reason the audit accepts it: libphonenumber parses the URI back to the
# same number, so it is a spelling of a phone number rather than a malformed one.
PHONE_RE = re.compile(r"(?:tel:)?\+?\d[\d ().-]{6,}\d(?:\s*(?:x|ext\.?)\s*\d{1,6})?", re.IGNORECASE)
_MONTH = r"[^\W\d_]{3,12}\.?"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATE_RE = re.compile(
    rf"\d{{4}}[./-]\d{{1,2}}[./-]\d{{1,2}}|\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{2,4}}"
    rf"|{_DAY}\.?\s+{_MONTH},?\s+\d{{2,4}}"
    rf"|{_MONTH}\s+{_DAY},?\s+\d{{2,4}}"
    rf"|{_MONTH}\s+\d{{4}}"
    rf"|\d{{8}}|\d{{4}}",
    re.IGNORECASE,
)
TIME_RE = re.compile(
    r"\d{1,2}:\d{2}(?::\d{2})?\s*(?:[ap]\.?m\.?)?(?:\s*[A-Za-z]{2,4})?|\d{1,2}\s*[ap]\.?m\.?", re.IGNORECASE
)
URL_RE = re.compile(r"(?:https?://|ftp://|www\.)\S+|[\w-]+(?:\.[\w-]+)+(?:/\S*)?", re.IGNORECASE)
# A host label of at least two letters must follow a dot: `example.com/x`, not `192.168.0.1`.
URL_TLD_RE = re.compile(r"\.[A-Za-z]{2,}(?:[/:?#]|$)")
USERNAME_RE = re.compile(r"@?[\w.\-]{2,40}")
AGE_RE = re.compile(r"\d{1,3}(?:\s*(?:years?|yrs?|y\.?o\.?)(?:\s*old)?)?", re.IGNORECASE)
BUILDING_NUMBER_RE = re.compile(r"\d{1,5}[A-Za-z]?(?:[/-]\d{1,4})?")
PLACE_RE = re.compile(r"[^\W\d_][^\d@/]{0,79}", re.UNICODE)
ADDRESS_RE = re.compile(r"(?=.*\d)(?=.*[^\W\d_])[^\n@]{5,120}", re.UNICODE)
IBAN_RE = re.compile(r"[A-Za-z]{2}\d{2}[A-Za-z0-9 ]{11,34}")
IPV6_RE = re.compile(r"(?=.*:)[0-9A-Fa-f:.]{2,45}(?:%\w+)?")
SSN_RE = re.compile(r"\d{3}-\d{2}-\d{4}|\d{3} \d{2} \d{4}|\d{9}")
MAC_RE = re.compile(rf"{MAC_COLON_RE.pattern}|{MAC_CISCO_RE.pattern}")
CARD_EXPIRY_RE = re.compile(r"(?:0?[1-9]|1[0-2])\s*/\s*(?:\d{2}|\d{4})")
CVV_RE = re.compile(r"\d{3,4}")
PIN_RE = re.compile(r"\d{4,8}")
VIN_RE = re.compile(r"[A-HJ-NPR-Za-hj-npr-z0-9]{17}")
LICENSE_PLATE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 -]{2,10}[A-Za-z0-9]")
API_KEY_RE = re.compile(r"[\w-]{16,}")
SECRET_RE = re.compile(r"\S{4,64}")
COOKIE_RE = re.compile(r"[\w-]+=\S+")

ID_KINDS = ("NATIONAL_ID", "PASSPORT", "DRIVER_LICENSE", "TAX_ID", "GENERIC_ID", "ACCOUNT_NUMBER")


def _digit_count(candidate: str) -> int:
    return len(DIGIT_RE.findall(candidate))


def _phone_bound(candidate: str) -> bool:
    return MIN_PHONE_DIGITS <= _digit_count(candidate) <= MAX_PHONE_DIGITS


def _card_bound(candidate: str) -> bool:
    low, high = CREDITCARD_DIGIT_RANGE
    return low <= _digit_count(candidate) <= high


def _ipv4_bound(candidate: str) -> bool:
    return all(0 <= int(part) <= 255 for part in candidate.split("."))


def _ipv6_bound(candidate: str) -> bool:
    try:
        ipaddress.IPv6Address(candidate.split("%", 1)[0])
    except ValueError:
        return False
    return True


def _name_bound(candidate: str) -> bool:
    return 1 <= len(candidate.split()) <= MAX_NAME_WORDS


def _place_bound(candidate: str) -> bool:
    return len(candidate.split()) <= MAX_PLACE_WORDS


def _address_bound(candidate: str) -> bool:
    return len(candidate.split()) >= 2


def _id_bound(candidate: str) -> bool:
    return _digit_count(candidate) >= MIN_ID_DIGITS


def _iban_bound(candidate: str) -> bool:
    low, high = IBAN_LENGTH_RANGE
    return low <= len(candidate.replace(" ", "")) <= high


def _url_bound(candidate: str) -> bool:
    return URL_TLD_RE.search(candidate) is not None


def _age_bound(candidate: str) -> bool:
    return int("".join(DIGIT_RE.findall(candidate))) <= MAX_AGE_VALUE


def _zipcode_bound(candidate: str) -> bool:
    return len(candidate) >= MIN_ZIPCODE_LENGTH and DIGIT_RE.search(candidate) is not None and len(candidate.split()) <= 2


EMAIL_LABEL = "EMAIL"
SHAPE_RE_BY_KIND: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        EMAIL_LABEL: PLAUSIBLE_RE_BY_FIELD["email"],
        "PHONE": PHONE_RE,
        "CREDIT_CARD": PLAUSIBLE_RE_BY_FIELD["credit_card_number"],
        "IPV4": PLAUSIBLE_RE_BY_FIELD["ip_address"],
        "IPV6": IPV6_RE,
        "MAC": MAC_RE,
        "SSN": SSN_RE,
        **{kind: IDENTIFIER_RE for kind in ID_KINDS},
        "IBAN": IBAN_RE,
        "DATE": DATE_RE,
        "DOB": DATE_RE,
        "TIME": TIME_RE,
        "CARD_EXPIRY": CARD_EXPIRY_RE,
        "URL": URL_RE,
        "USERNAME": USERNAME_RE,
        "AGE": AGE_RE,
        "ZIPCODE": ZIPCODE_RE,
        "BUILDING_NUMBER": BUILDING_NUMBER_RE,
        "PERSON_NAME": PLAUSIBLE_RE_BY_FIELD["name"],
        "CITY": PLACE_RE,
        "COUNTRY": PLACE_RE,
        "STREET": PLACE_RE,
        "ADDRESS": ADDRESS_RE,
        "CVV": CVV_RE,
        "PIN": PIN_RE,
        "VEHICLE_IDENTIFIER": VIN_RE,
        "LICENSE_PLATE": LICENSE_PLATE_RE,
        "API_KEY": API_KEY_RE,
        "PASSWORD": SECRET_RE,
        "PASS": SECRET_RE,
        "HTTP_COOKIE": COOKIE_RE,
    }
)
POST_CHECK_BY_KIND: Mapping[str, Callable[[str], bool]] = MappingProxyType(
    {
        "PHONE": _phone_bound,
        "CREDIT_CARD": _card_bound,
        "IPV4": _ipv4_bound,
        "IPV6": _ipv6_bound,
        **{kind: _id_bound for kind in ID_KINDS},
        "IBAN": _iban_bound,
        "URL": _url_bound,
        "AGE": _age_bound,
        "ZIPCODE": _zipcode_bound,
        "PERSON_NAME": _name_bound,
        "CITY": _place_bound,
        "COUNTRY": _place_bound,
        "STREET": _place_bound,
        "ADDRESS": _address_bound,
    }
)
# Most specific shape first, so a candidate is named by the narrowest kind it fits (a date is also a phone shape,
# so DATE precedes PHONE); DOB folds onto DATE and the id kinds onto GENERIC_ID because their shapes are identical.
LOOKS_LIKE_ORDER = (
    "EMAIL",
    "URL",
    "IPV6",
    "MAC",
    "IPV4",
    "IBAN",
    "CREDIT_CARD",
    "SSN",
    "DATE",
    "PHONE",
    "TIME",
    "CARD_EXPIRY",
    "VEHICLE_IDENTIFIER",
    "ZIPCODE",
    "AGE",
    "BUILDING_NUMBER",
    "GENERIC_ID",
    "ADDRESS",
    "PERSON_NAME",
    "USERNAME",
    "CITY",
)

# What the anonymizers emit instead of a surrogate: a stated convention, kept tight (`user12345` and
# `Phone_Number_1` count, an organisation named "Test Labs" does not) and auditable through the examples.
PLACEHOLDER_RE = re.compile(
    r"""
    (?<![A-Za-z])(?:anonymi[sz]ed?|anon|synth\w*|dummy|fake|placeholder|redacted|masked|removed|hidden|generic
        |to\ be\ (?:assigned|completed)|jane\ doe|john\ doe)(?![A-Za-z])
  | ^\[[^\]]{1,40}\]$ | ^<[^>]{1,40}>$ | \[MASKED_[A-Z_]+\]
  | ^(?=.*x{3,})[x\s\-.()*\#]+$ | ^[*\#_]{3,}$
  | ^user[_\s-]?\d+$
  | ^[^\W\d_][\w\- ]*_\d+$
  | @(?:example|domain|test|anonymized)\.(?:com|org|net)\b
  | ^n/?a$
    """,
    re.VERBOSE | re.IGNORECASE,
)


def email_underneath(candidate: str) -> str:
    """The address under an `[at]` / `(dot)` obfuscation (`ada [at] x [dot] org`, `ada [at] x . org`), the spaces such
    a rendering puts around `@` and `.` removed. A string without the tokens comes back as it is, so `ada @ x . org`
    stays malformed: spacing is tolerated only as part of the obfuscation.
    """
    recovered = DOT_TOKEN_RE.sub(".", AT_TOKEN_RE.sub("@", candidate))
    if recovered == candidate:
        return candidate
    return SPACED_SEPARATOR_RE.sub(r"\1", recovered).strip()


def shape_verdict(candidate: str, label: str) -> str:
    """Whether `candidate` is shaped like a `label` value: same_type, other_shape, or unchecked for shapeless kinds."""
    pattern = SHAPE_RE_BY_KIND.get(label)
    if pattern is None:
        return UNCHECKED
    candidate = trim_candidate(candidate)
    if not candidate or len(candidate) > MAX_CANDIDATE_LENGTH:
        return OTHER_SHAPE
    # An obfuscated address (`ada [at] x (dot) org`) is a value of the kind: it is judged on the address underneath.
    if label == EMAIL_LABEL:
        candidate = email_underneath(candidate)
    if pattern.fullmatch(candidate) is None:
        return OTHER_SHAPE
    post_check = POST_CHECK_BY_KIND.get(label)
    return SAME_TYPE if post_check is None or post_check(candidate) else OTHER_SHAPE


def looks_like(candidate: str) -> str:
    """The narrowest kind whose shape `candidate` fits, or `NO_KIND`."""
    for kind in LOOKS_LIKE_ORDER:
        if shape_verdict(candidate, kind) == SAME_TYPE:
            return kind
    return NO_KIND


def is_placeholder(candidate: str) -> bool:
    """Whether the surrogate is a stand-in token rather than a value (`anonymized_phone1`, `XXX-XX-XXXX`, `[Name]`)."""
    return PLACEHOLDER_RE.search(candidate.strip()) is not None
