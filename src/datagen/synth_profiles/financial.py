"""Payment cards and IBANs, both pure arithmetic.

Cards are a check digit over an issuer table. IBANs use `stdnum`'s registry and check digits;
the four countries with a second national check inside the BBAN (BE, ES, ME, NO) are handled by
searching one window of the BBAN against the validator rather than reimplementing them.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import stdnum
from stdnum import iban, luhn

from . import tables
from .constants import ALNUM, DIGITS, UPPER
from .rng import random_string

# `iban.dat` writes each BBAN as a run of `<length>!<type>` groups: `4!n4!n12!c`.
BBAN_TOKEN_RE = re.compile(r"(\d+)!([nac])")
ALPHABET_BY_TOKEN = {"n": DIGITS, "a": UPPER, "c": ALNUM}
# Fresh BBANs to draw before giving up; the national check is repaired in place, so one is normally enough.
IBAN_BBAN_ATTEMPTS = 4
# Total index space the card decode covers; each issuer range owns a slice proportional to its weight.
CARD_INDEX_SPACE = 100_000_000
CVV_LENGTH = 3
AMEX_CVV_LENGTH = 4
AMEX_BRAND = "amex"
CARD_EXPIRY_MIN_YEARS = 1
CARD_EXPIRY_MAX_YEARS = 6


@dataclass(frozen=True)
class CardRange:
    """One issuer range and the slice of the index space it owns."""

    brand: str
    iin: str
    length: int
    offset: int
    capacity: int


@lru_cache(maxsize=1)
def card_ranges() -> tuple[tuple[CardRange, ...], tuple[int, ...]]:
    """The issuer table with cumulative offsets, plus the offsets alone for bisecting.

    Weighting is expressed as capacity rather than as a repeated draw, so the index decode stays injective.
    """
    ranges: list[CardRange] = []
    offset = 0
    total_weight = sum(weight for *_, weight in tables.CARD_IIN_WEIGHTS)
    for brand, iin, length, weight in tables.CARD_IIN_WEIGHTS:
        capacity = max(1, int(CARD_INDEX_SPACE * weight / total_weight))
        body_space = 10 ** (length - len(iin) - 1)
        if capacity > body_space:
            raise ValueError(f"{brand} {iin}: capacity {capacity} exceeds body space {body_space}")
        ranges.append(CardRange(brand, iin, length, offset, capacity))
        offset += capacity
    return tuple(ranges), tuple(r.offset for r in ranges)


def card_capacity() -> int:
    return sum(r.capacity for r in card_ranges()[0])


def card_for(index: int) -> str:
    """The `index`-th card number, Luhn-valid and unique in `index`; callers pass an already-permuted index."""
    ranges, offsets = card_ranges()
    total = card_capacity()
    if not 0 <= index < total:
        raise ValueError(f"card index {index} exceeds capacity {total}")
    issuer = ranges[bisect.bisect_right(offsets, index) - 1]
    partial = f"{issuer.iin}{index - issuer.offset:0{issuer.length - len(issuer.iin) - 1}d}"
    return partial + luhn.calc_check_digit(partial)


def card_brand(number: str) -> str:
    return next((issuer.brand for issuer in card_ranges()[0] if number.startswith(issuer.iin)), "")


def cvv_for(number: str, rng: np.random.Generator) -> str:
    """Three digits, or four for American Express, which is the only brand that differs."""
    return random_string(rng, DIGITS, AMEX_CVV_LENGTH if card_brand(number) == AMEX_BRAND else CVV_LENGTH)


def card_expiry(reference: date, rng: np.random.Generator) -> str:
    """`MM/YY`, always in the future relative to the build's reference date."""
    year = reference.year + int(rng.integers(CARD_EXPIRY_MIN_YEARS, CARD_EXPIRY_MAX_YEARS + 1))
    month = int(rng.integers(1, 13))
    return f"{month:02d}/{year % 100:02d}"


@lru_cache(maxsize=1)
def bban_structures() -> dict[str, str]:
    """Country -> BBAN structure string, read from `stdnum`'s own `iban.dat` so generation and validation agree."""
    structures: dict[str, str] = {}
    for line in (Path(stdnum.__file__).parent / "iban.dat").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        country, _, rest = line.partition(" ")
        match = re.search(r'bban="([^"]*)"', rest)
        if match and len(country) == 2:
            structures[country.upper()] = match.group(1)
    return structures


def _assemble(country: str, bban: str) -> str:
    return f"{country}{iban.calc_check_digits(country + '00' + bban)}{bban}"


# Country -> the window that fixed its BBAN last time, so the search runs once per country (per process).
_REPAIR_WINDOW_BY_COUNTRY: dict[str, tuple[int, int]] = {}


def _repair_bban(country: str, structure: str, bban: str) -> str | None:
    """Overwrite one narrow all-digit window of `bban` (pairs first, then single digits) until the IBAN validates."""
    kinds = [token for length, token in BBAN_TOKEN_RE.findall(structure) for _ in range(int(length))]
    numeric = [index for index, token in enumerate(kinds) if ALPHABET_BY_TOKEN[token] == DIGITS]
    numeric_set = set(numeric)
    windows = tuple((index, 2) for index in numeric if index + 1 in numeric_set) + tuple((i, 1) for i in numeric)
    cached = _REPAIR_WINDOW_BY_COUNTRY.get(country)
    for start, width in ((cached,) if cached else ()) + tuple(w for w in windows if w != cached):
        for value in range(10**width):
            candidate = _assemble(country, f"{bban[:start]}{value:0{width}d}{bban[start + width:]}")
            if iban.is_valid(candidate):
                _REPAIR_WINDOW_BY_COUNTRY[country] = (start, width)
                return candidate
    return None


def iban_for(country: str, rng: np.random.Generator) -> str | None:
    """A valid IBAN for the country (`check_country=True`), or None when it has no registry entry.

    The national check window is not known in advance (Spain's sits at offsets 8-9, Norway's is a
    single digit), so it is searched for and then remembered per country.
    """
    structure = bban_structures().get(country.upper())
    if structure is None:
        return None
    for _ in range(IBAN_BBAN_ATTEMPTS):
        # One draw per `<length>!<type>` group of the structure, in order.
        groups = BBAN_TOKEN_RE.findall(structure)
        bban = "".join(random_string(rng, ALPHABET_BY_TOKEN[token], int(length)) for length, token in groups)
        candidate = _assemble(country, bban)
        if iban.is_valid(candidate):
            return candidate
        repaired = _repair_bban(country, structure, bban)
        if repaired is not None:
            return repaired
    return None


def format_card(number: str, style: str) -> str:
    """One of the spellings `CREDITCARD_RE` accepts: grouped by four (Amex 4-6-5), hyphenated, or bare."""
    if style == "bare":
        return number
    if card_brand(number) == AMEX_BRAND:
        groups = (number[:4], number[4:10], number[10:])
    else:
        groups = tuple(number[i : i + 4] for i in range(0, len(number), 4))
    return ("-" if style == "hyphen" else " ").join(groups)


def format_iban(value: str, style: str) -> str:
    if style == "grouped":
        return " ".join(value[i : i + 4] for i in range(0, len(value), 4))
    return value.lower() if style == "lower" else value
