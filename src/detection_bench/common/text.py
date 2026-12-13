"""Character folding and text-search primitives.

`strip_marks` is the fold under the gazetteer keys baked into every reference array on disk: do not change it.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from .value_patterns import HYPHEN_EQUIVALENTS, SPACE_EQUIVALENTS

# Latin-script characters NFKD cannot decompose to ASCII.
ASCII_FOLD_BY_CHAR = {
    "ß": "ss",
    "æ": "ae",
    "œ": "oe",
    "ø": "o",
    "đ": "d",
    "ð": "d",
    "þ": "th",
    "ł": "l",
    "ı": "i",
}

# `[\W_]` rather than `[^0-9a-z]`, which would fold every non-Latin script to the empty string.
NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)

MATCH_TABLE = str.maketrans(
    {**{c: " " for c in SPACE_EQUIVALENTS}, **{c: "-" for c in HYPHEN_EQUIVALENTS}}
)


def strip_marks(text: str, *, ascii_fold: bool = False) -> str:
    """Casefolded NFKD text with combining marks dropped; `ascii_fold` first maps `ß`, `ł`, `ø` to ASCII."""
    pre = "".join(ASCII_FOLD_BY_CHAR.get(c, c) for c in text.casefold()) if ascii_fold else text.casefold()
    decomposed = unicodedata.normalize("NFKD", pre)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def is_ascii_foldable(text: str) -> bool:
    """Whether the string is written in the Latin script, once accents are folded away."""
    folded = "".join(ASCII_FOLD_BY_CHAR.get(c, c) for c in text)
    decomposed = unicodedata.normalize("NFKD", folded)
    return all(c.isascii() for c in decomposed if c.isalpha())


@lru_cache(maxsize=100_000)
def digit_pattern(value: str) -> re.Pattern[str] | None:
    """A separator-tolerant regex over the digits of a numeric value, or None below seven digits."""
    digits = re.sub(r"\D", "", value)
    if len(digits) < 7:
        return None
    body = r"[ .\-()]?".join(re.escape(d) for d in digits)
    return re.compile(rf"(?<!\d){body}(?!\d)")


# One document is folded once per gold value, name token and sweep threshold otherwise; the fold is ~20 % of a
# sweep's time without this. Strings hash once, and a few thousand entries hold every string of a record in flight.
@lru_cache(maxsize=4096)
def match_view(text: str) -> str:
    """`text` with space / hyphen lookalikes folded one-to-one, so a span in the view is a span in `text`."""
    return text.translate(MATCH_TABLE)


def strip_diacritics(text: str) -> str:
    """`text` with combining marks dropped and `ß`, `ł`, `ø` mapped to ASCII, case and spacing kept.

    The case-preserving sibling of `strip_marks`: `Zoë Müller` -> `Zoe Muller`, `Łukasz` -> `Lukasz`, while
    `JOHN  smith` is returned as is. Only marks on ASCII base letters go: a Cyrillic `й` or a Greek `ά` also
    decomposes under NFKD, but its mark is part of the letter, so non-Latin characters pass through untouched.
    """
    return "".join(_strip_char_marks(_fold_char(char)) for char in text)


def _fold_char(char: str) -> str:
    mapped = ASCII_FOLD_BY_CHAR.get(char.lower())
    if mapped is None:
        return char
    return mapped.upper() if char.isupper() else mapped


def _strip_char_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    if not decomposed or not decomposed[0].isascii():
        return text
    return "".join(char for char in decomposed if not unicodedata.combining(char))
