"""Character folding and text-search primitives.

The folds share `strip_marks` but differ in what they do with non-alphanumerics. They are not
interchangeable: the gazetteer form is baked into every reference array on disk.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache

from .value_patterns import HYPHEN_EQUIVALENTS, SPACE_EQUIVALENTS

# Latin-script characters NFKD cannot decompose to ASCII.
ASCII_FOLD_BY_CHAR = {"ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "đ": "d", "ð": "d", "þ": "th", "ł": "l", "ı": "i"}
_ASCII_FOLD_TABLE = str.maketrans(ASCII_FOLD_BY_CHAR)

# `[\W_]` rather than `[^0-9a-z]`, which would fold every non-Latin script to the empty string.
NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)

# Values this short or purely numeric need non-alphanumeric boundaries to count as a match.
MIN_UNANCHORED_LENGTH = 4

MATCH_TABLE = str.maketrans({**{c: " " for c in SPACE_EQUIVALENTS}, **{c: "-" for c in HYPHEN_EQUIVALENTS}})

_DIGIT_RE = re.compile(r"\d")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)


def _nfkd(text: str) -> str:
    return unicodedata.normalize("NFKD", text)


def strip_marks(text: str, *, ascii_fold: bool = False) -> str:
    """Casefolded NFKD text with combining marks dropped; `ascii_fold` first maps `ß`, `ł`, `ø` to ASCII."""
    folded = text.casefold().translate(_ASCII_FOLD_TABLE) if ascii_fold else text.casefold()
    return "".join(c for c in _nfkd(folded) if not unicodedata.combining(c))


def ascii_name_token(text: str) -> str:
    """Lowercase ASCII letters/digits of `text`, diacritics stripped; '' when none survive."""
    return "".join(c for c in _nfkd(text.lower().translate(_ASCII_FOLD_TABLE)) if c.isascii() and c.isalnum())


def is_ascii_foldable(text: str) -> bool:
    """Whether the string is written in the Latin script, once accents are folded away."""
    return all(c.isascii() for c in _nfkd(text.translate(_ASCII_FOLD_TABLE)) if c.isalpha())


def is_latin_script(text: str) -> bool:
    """Whether every letter is Latin-script, which is what decides if a romanization is needed."""
    return all(not char.isalpha() or "LATIN" in unicodedata.name(char, "") for char in text)


def _is_boundary(text: str, start: int, end: int) -> bool:
    """No letter or decimal digit beside `[start, end)`; `str.isalnum` would also count superscripts and footnotes."""
    neighbours = (text[start - 1] if start else "") + text[end : end + 1]
    return not any(c.isalpha() or c.isdecimal() for c in neighbours)


def overlaps_any(start: int, end: int, regions: Iterable[tuple[int, int]]) -> bool:
    """Whether `[start, end)` overlaps any of the `(start, end)` regions."""
    return any(region_start < end and start < region_end for region_start, region_end in regions)


def find_all(text: str, value: str, claimed: list[tuple[int, int]], require_boundary: bool) -> list[tuple[int, int]]:
    """All non-overlapping occurrences of `value` outside already-claimed regions."""
    hits: list[tuple[int, int]] = []
    cursor = 0
    while (start := text.find(value, cursor)) != -1:
        end = cursor = start + len(value)
        if (not require_boundary or _is_boundary(text, start, end)) and not overlaps_any(start, end, claimed):
            hits.append((start, end))
    return hits


@lru_cache(maxsize=100_000)
def digit_pattern(value: str) -> re.Pattern[str] | None:
    """A separator-tolerant regex over the digits of a numeric value, or None below seven digits."""
    digits = re.sub(r"\D", "", value)
    if len(digits) < 7:
        return None
    body = r"[ .\-()]?".join(re.escape(d) for d in digits)
    return re.compile(rf"(?<!\d){body}(?!\d)")


def shape_signature(value: str) -> str:
    """Letters to `A` then digits to `D`, else kept; the other order would treat the `D`s as letters."""
    return _DIGIT_RE.sub("D", _LETTER_RE.sub("A", value))


# One document is folded once per gold value, name token and sweep threshold otherwise; the fold is ~20 % of a
# sweep's time without this. Strings hash once, and a few thousand entries hold every string of a record in flight.
@lru_cache(maxsize=4096)
def match_view(text: str) -> str:
    """`text` with space / hyphen lookalikes folded one-to-one, so a span in the view is a span in `text`."""
    return text.translate(MATCH_TABLE)


def strip_diacritics(text: str) -> str:
    """The case-preserving sibling of `strip_marks`: `Zoë Müller` -> `Zoe Muller`, `Łukasz` -> `Lukasz`.

    Only marks on ASCII base letters go: a Cyrillic `й` or a Greek `ά` also decomposes under NFKD, but its mark is
    part of the letter, so non-Latin characters pass through untouched.
    """
    return "".join(_strip_char_diacritics(char) for char in text)


def _strip_char_diacritics(char: str) -> str:
    mapped = ASCII_FOLD_BY_CHAR.get(char.lower())
    if mapped is not None:
        return mapped.upper() if char.isupper() else mapped
    decomposed = _nfkd(char)
    if not decomposed[0].isascii():
        return char
    return "".join(c for c in decomposed if not unicodedata.combining(c))
