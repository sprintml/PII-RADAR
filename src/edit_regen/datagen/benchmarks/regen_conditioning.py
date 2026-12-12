"""Whether ReGen writes the values of its conditioning profile (trimmed: `canonical` only).

Trimmed copy for regen_train's `src/edit_regen/datagen`: only `canonical`, the spelling-free form of a value that
`persons` compares distinct values in, and what it uses, are kept, verbatim, from pii_masker's
`src/benchmarks/regen_conditioning.py` (commit 0cecc09). `trim_candidate` is inlined from pii_masker's
`src/blind_mia/regen_slots.py` (not ported). The provenance analysis is scrubber-benchmark code and is not ported.
"""

from __future__ import annotations

import ipaddress
import re
from functools import lru_cache
from typing import Final

import phonenumbers

from . import structural_checks as sc
from .shapes import DIGIT_RE, email_underneath

# `blind_mia.regen_slots.CANDIDATE_STRIP_CHARS` / `trim_candidate`, inlined: `blind_mia` is not ported.
CANDIDATE_STRIP_CHARS = " \t\r\n,;:()[]{}<>-"
_ALNUM_RE = re.compile(r"[^\W_]+", re.UNICODE)
IP_KINDS: Final = frozenset({"IPV4", "IPV6"})


def trim_candidate(text: str) -> str:
    return text.strip(CANDIDATE_STRIP_CHARS)


def _alnum(value: str) -> str:
    return "".join(_ALNUM_RE.findall(value)).casefold()


def _digits(value: str) -> str:
    return "".join(DIGIT_RE.findall(value))


@lru_cache(maxsize=65536)
def canonical(value: str, kind: str, region: str | None = None) -> str:
    """The spelling-free form of a value of `kind`; `region` is the country a national-format phone number is read in."""
    text = trim_candidate(value)
    if kind == "EMAIL":
        return email_underneath(text).casefold()
    if kind == "PHONE":
        try:
            number = phonenumbers.parse(
                sc.with_area_code_parenthesis(text), region or sc.NANP_REGION
            )
        except phonenumbers.NumberParseException:
            return _digits(text)
        return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)
    if kind == "CREDIT_CARD":
        return _digits(text)
    if kind == "CARD_EXPIRY":
        match = re.fullmatch(r"(\d{1,2})\s*[/.-]\s*(\d{2}|\d{4})", text)
        if match is not None:
            month, year = map(int, match.groups())
            if 1 <= month <= 12:
                return f"{year + 2000 if year < 100 else year:04d}-{month:02d}"
        match = re.fullmatch(r"(\d{4})\s*[/.-]\s*(\d{1,2})", text)
        if match is not None:
            year, month = map(int, match.groups())
            if 1 <= month <= 12:
                return f"{year:04d}-{month:02d}"
        return _alnum(text)
    if kind == "DOB":
        day = sc.calendar_day(text)
        return day.isoformat() if day is not None else text.casefold()
    if kind in IP_KINDS:
        try:
            return ipaddress.ip_address(text.split("%", 1)[0]).compressed
        except ValueError:
            return text.casefold()
    return _alnum(text)
