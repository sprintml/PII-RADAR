"""Pure, corpus-aware semantic checks shared by training and evaluation.

These checks validate syntax and arithmetic, not whether identifiers were issued.
IBAN: ISO 7064 MOD 97-10 (SWIFT IBAN FAQ); IP: RFC 3986 section 3.2.2.
Email obfuscation spellings are corpus conventions, not SMTP syntax.
``None`` means the value does not have a supported, checkable layout.
"""

from __future__ import annotations

import calendar
import datetime
import ipaddress
import re
from dataclasses import dataclass


SEMANTIC_FIELDS = {
    "credit_card_number": "luhn",
    "iban": "iban_mod97",
    "date_of_birth": "calendar_date",
    "card_expiry": "expiry_month",
    "cvv": "cvv_digits",
    "ip_address": "ip_address",
    "mac_address": "mac_hex",
    "email": "email_structure",
}


def rule_name(field: str) -> str | None:
    return SEMANTIC_FIELDS.get(field)


MONTHS = {name.lower(): index for index, name in enumerate(calendar.month_name) if name}
MONTHS.update({name.lower(): index for index, name in enumerate(calendar.month_abbr) if name})
MONTHS["sept"] = 9


@dataclass(frozen=True)
class DateLayout:
    year: tuple[int, int]
    first: tuple[int, int]
    second: tuple[int, int]
    # first/second mean month/day for ymd and mdy, day/month for dmy.
    order: str
    named_month: bool = False


def date_layout(value: str) -> DateLayout | None:
    numeric = re.fullmatch(r"([0-9]{1,4})([-/.])([0-9]{1,2})\2([0-9]{1,4})", value)
    if numeric:
        if len(numeric[1]) == 4 and len(numeric[4]) <= 2 and numeric[2] != ".":
            return DateLayout(numeric.span(1), numeric.span(3), numeric.span(4), "ymd")
        if len(numeric[4]) == 4 and len(numeric[1]) <= 2:
            return DateLayout(
                numeric.span(4), numeric.span(1), numeric.span(3),
                "either" if numeric[2] == "/" else "dmy",
            )
        return None
    day_first = re.fullmatch(r"([0-9]{1,2}) ([A-Za-z]+)\.? ([0-9]{4})", value)
    if day_first:
        return DateLayout(day_first.span(3), day_first.span(1), day_first.span(2), "dmy", True)
    month_first = re.fullmatch(r"([A-Za-z]+)\.? ([0-9]{1,2}),? ([0-9]{4})", value)
    if month_first:
        return DateLayout(month_first.span(3), month_first.span(1), month_first.span(2), "mdy", True)
    return None


def _calendar_valid(year: int, month: int, day: int) -> bool:
    try:
        datetime.date(year, month, day)
    except ValueError:
        return False
    return True


def date_valid(value: str) -> bool | None:
    layout = date_layout(value)
    if layout is None:
        return None
    year = int(value[slice(*layout.year)])
    first = value[slice(*layout.first)]
    second = value[slice(*layout.second)]
    if layout.named_month:
        if layout.order == "dmy":
            return _calendar_valid(year, MONTHS.get(second.lower(), 0), int(first))
        return _calendar_valid(year, MONTHS.get(first.lower(), 0), int(second))
    left, right = int(first), int(second)
    if layout.order == "dmy":
        return _calendar_valid(year, right, left)
    if layout.order == "either":
        return _calendar_valid(year, left, right) or _calendar_valid(year, right, left)
    return _calendar_valid(year, left, right)


def card_digits(value: str) -> str | None:
    if not re.fullmatch(r"[0-9 -]+", value):
        return None
    digits = value.replace(" ", "").replace("-", "")
    return digits if len(digits) >= 12 else None


def luhn_remainder(digits: str) -> int:
    total = 0
    for index, character in enumerate(reversed(digits)):
        digit = int(character)
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10


def normalized_iban(value: str) -> str | None:
    raw = value.replace(" ", "")
    if not raw.isascii():
        return None
    compact = raw.upper()
    if not 15 <= len(compact) <= 34 or not re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]+", compact):
        return None
    return compact


def iban_remainder(compact: str) -> int:
    remainder = 0
    for character in compact[4:] + compact[:4]:
        if "0" <= character <= "9":
            remainder = (10 * remainder + int(character)) % 97
        else:
            remainder = (100 * remainder + ord(character) - ord("A") + 10) % 97
    return remainder


def expiry_layout(value: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"([0-9]{2})[/\-]([0-9]{2}|[0-9]{4})", value)
    return match.span(1) if match else None


def _ip_valid(value: str) -> bool | None:
    # Zone identifiers describe interfaces and are not part of this address rule.
    if "%" in value:
        return None
    if ":" not in value and not re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", value):
        return None
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


def _mac_valid(value: str) -> bool | None:
    layout = (
        re.fullmatch(r"[A-Za-z0-9]{2}([:-])[A-Za-z0-9]{2}(?:\1[A-Za-z0-9]{2}){4}", value)
        or re.fullmatch(r"[A-Za-z0-9]{4}(?:\.[A-Za-z0-9]{4}){2}", value)
        or re.fullmatch(r"[A-Za-z0-9]{12}", value)
    )
    if not layout:
        return None
    return all(character in "0123456789abcdefABCDEF:-." for character in value)


_AT_MARKER = re.compile(r"@|\[at\]|\(at\)", re.IGNORECASE)
_DOT_MARKER = re.compile(r"\[dot\]", re.IGNORECASE)


def email_marker_spans(value: str) -> tuple[tuple[int, int], ...]:
    return tuple(match.span() for pattern in (_AT_MARKER, _DOT_MARKER) for match in pattern.finditer(value))


def _email_valid(value: str) -> bool | None:
    normalized = _AT_MARKER.sub("@", _DOT_MARKER.sub(".", value))
    if not value:
        return None
    if normalized.count("@") != 1 or any(character.isspace() for character in normalized):
        return False
    local, domain = normalized.split("@")
    if not local or not domain or any(character in "[]()" for character in normalized):
        return False
    labels = domain.split(".")
    return len(labels) >= 2 and all(labels)


def semantic_valid(field: str, value: str) -> bool | None:
    """Return validity, or None for unsupported fields/layouts.

    IBAN checks the generic grammar and mod97 only, not registered country/BBAN
    formats. Dates have no age or time-relative bounds. IP checks do not impose
    routability, and email checks do not imply deliverability.
    """
    if field == "credit_card_number":
        digits = card_digits(value)
        return None if digits is None else luhn_remainder(digits) == 0
    if field == "iban":
        compact = normalized_iban(value)
        return None if compact is None else iban_remainder(compact) == 1
    if field == "date_of_birth":
        return date_valid(value)
    if field == "card_expiry":
        span = expiry_layout(value)
        return None if span is None else 1 <= int(value[slice(*span)]) <= 12
    if field == "cvv":
        if len(value) not in (3, 4):
            return None
        return bool(re.fullmatch(r"[0-9]+", value))
    if field == "ip_address":
        return _ip_valid(value)
    if field == "mac_address":
        return _mac_valid(value)
    if field == "email":
        return _email_valid(value)
    return None
