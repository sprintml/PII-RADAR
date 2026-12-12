"""Payment cards and IBANs, both pure arithmetic.

Cards are a check digit over an issuer table. IBANs use `stdnum`'s registry and check digits;
the four countries with a second national check inside the BBAN (BE, ES, ME, NO) are handled by
searching one window of the BBAN against the validator rather than reimplementing them.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
from stdnum import iban, luhn

from . import tables

DIGITS = "0123456789"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALNUM = DIGITS + UPPER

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

    @property
    def body_length(self) -> int:
        """Digits between the IIN and the Luhn check digit."""
        return self.length - len(self.iin) - 1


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
        body_length = length - len(iin) - 1
        body_space = 10**body_length
        if capacity > body_space:
            raise ValueError(f"{brand} {iin}: capacity {capacity} exceeds body space {body_space}")
        ranges.append(CardRange(brand, iin, length, offset, capacity))
        offset += capacity
    return tuple(ranges), tuple(r.offset for r in ranges)


def card_capacity() -> int:
    ranges, _ = card_ranges()
    return sum(r.capacity for r in ranges)


def card_for(index: int) -> str:
    """The `index`-th card number, Luhn-valid and unique in `index`; callers pass an already-permuted index."""
    ranges, offsets = card_ranges()
    total = card_capacity()
    if not 0 <= index < total:
        raise ValueError(f"card index {index} exceeds capacity {total}")
    position = bisect.bisect_right(offsets, index) - 1
    issuer = ranges[position]
    body = f"{index - issuer.offset:0{issuer.body_length}d}"
    partial = f"{issuer.iin}{body}"
    return partial + luhn.calc_check_digit(partial)


def card_brand(number: str) -> str:
    ranges, _ = card_ranges()
    for issuer in ranges:
        if number.startswith(issuer.iin):
            return issuer.brand
    return ""


def cvv_for(number: str, rng: np.random.Generator) -> str:
    """Three digits, or four for American Express, which is the only brand that differs."""
    length = AMEX_CVV_LENGTH if card_brand(number) == AMEX_BRAND else CVV_LENGTH
    return "".join(DIGITS[i] for i in rng.integers(0, 10, size=length))


def card_expiry(reference: date, rng: np.random.Generator) -> str:
    """`MM/YY`, always in the future relative to the build's reference date."""
    year = reference.year + int(rng.integers(CARD_EXPIRY_MIN_YEARS, CARD_EXPIRY_MAX_YEARS + 1))
    month = int(rng.integers(1, 13))
    return f"{month:02d}/{year % 100:02d}"


@lru_cache(maxsize=1)
def bban_structures() -> dict[str, str]:
    """Country -> BBAN structure string, read from `stdnum`'s own `iban.dat` so generation and validation agree."""
    import stdnum

    path = Path(stdnum.__file__).parent / "iban.dat"
    structures: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        country, _, rest = line.partition(" ")
        match = re.search(r'bban="([^"]*)"', rest)
        if match and len(country) == 2:
            structures[country.upper()] = match.group(1)
    return structures


def _random_bban(structure: str, rng: np.random.Generator) -> str:
    out: list[str] = []
    for length, token in BBAN_TOKEN_RE.findall(structure):
        alphabet = ALPHABET_BY_TOKEN[token]
        out.extend(alphabet[i] for i in rng.integers(0, len(alphabet), size=int(length)))
    return "".join(out)


def _assemble(country: str, bban: str) -> str:
    return f"{country}{iban.calc_check_digits(country + '00' + bban)}{bban}"


def _digit_windows(structure: str) -> tuple[tuple[int, int], ...]:
    """One- and two-character all-digit windows of a BBAN, as `(start, width)`, pairs first."""
    kinds: list[str] = []
    for length, token in BBAN_TOKEN_RE.findall(structure):
        kinds.extend(token * int(length))
    numeric = [index for index, token in enumerate(kinds) if ALPHABET_BY_TOKEN[token] == DIGITS]
    numeric_set = set(numeric)
    pairs = tuple((index, 2) for index in numeric if index + 1 in numeric_set)
    return pairs + tuple((index, 1) for index in numeric)


@lru_cache(maxsize=1)
def _repair_window_cache() -> dict[str, tuple[int, int]]:
    """Country -> the window that fixed its BBAN last time, so the search runs once per country."""
    return {}


def _repair_bban(country: str, structure: str, bban: str) -> str | None:
    """Overwrite one narrow window of `bban` until the whole IBAN validates."""
    cached = _repair_window_cache().get(country)
    windows = _digit_windows(structure)
    for start, width in ((cached,) if cached else ()) + tuple(w for w in windows if w != cached):
        for value in range(10**width):
            patched = f"{bban[:start]}{value:0{width}d}{bban[start + width:]}"
            candidate = _assemble(country, patched)
            if iban.is_valid(candidate):
                _repair_window_cache()[country] = (start, width)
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
        bban = _random_bban(structure, rng)
        candidate = _assemble(country, bban)
        if iban.is_valid(candidate):
            return candidate
        repaired = _repair_bban(country, structure, bban)
        if repaired is not None:
            return repaired
    return None


def iban_countries() -> tuple[str, ...]:
    return tuple(sorted(bban_structures()))


def format_card(number: str, style: str) -> str:
    """One of the spellings `CREDITCARD_RE` accepts: grouped by four, hyphenated, or bare."""
    if style == "bare":
        return number
    groups = _card_groups(number)
    separator = "-" if style == "hyphen" else " "
    return separator.join(groups)


def _card_groups(number: str) -> Sequence[str]:
    if card_brand(number) == AMEX_BRAND:
        return (number[:4], number[4:10], number[10:])
    return tuple(number[i : i + 4] for i in range(0, len(number), 4))


def format_iban(value: str, style: str) -> str:
    if style == "grouped":
        return " ".join(value[i : i + 4] for i in range(0, len(value), 4))
    if style == "lower":
        return value.lower()
    return value
