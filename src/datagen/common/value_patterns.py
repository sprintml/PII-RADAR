"""Value-shape regexes and bounds shared by pool cleaning, validation and synthesis."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

SPACE_EQUIVALENTS = "\u202f\u00a0\u2009\u2007\u2028\u2029\x85\x0b\x0c"
HYPHEN_EQUIVALENTS = "\u2010\u2011"
ZERO_WIDTH = "\u200b\u200c\u200d\ufeff"
NORMALIZATION_TABLE = str.maketrans(
    {
        **{c: " " for c in SPACE_EQUIVALENTS},
        **{c: "-" for c in HYPHEN_EQUIVALENTS},
        **{c: None for c in ZERO_WIDTH},
    }
)

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
TELEPHONE_RE = re.compile(r"\+?[0-9()\-. x]+")
ZIPCODE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 \-]{0,8}[A-Za-z0-9]")
BUILDINGNUM_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z /\-]{0,8}[0-9A-Za-z]?")
IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .\-/]{2,30}[A-Za-z0-9]")
CREDITCARD_RE = re.compile(r"[0-9][0-9 \-]{10,24}[0-9]")
AGE_RE = re.compile(r"[0-9]{1,3}")
NON_DIGITS_RE = re.compile(r"[^0-9]")

# Letter ranges per OpenPII script, for script-consistency checks on names and places.
LETTERS_BY_SCRIPT = {
    "Latn": "A-Za-zÀ-ɏḀ-ỿ",
    "Cyrl": "Ѐ-ӿ",
    "Grek": "Ͱ-Ͽἀ-῿",
    "Hang": "가-힯",
    "Hans": "一-鿿",
    "Jpan": "぀-ヿ一-鿿・ー",
}
# Union class for Privasis multilingual profiles, whose names may use any of the scripts above.
LETTERS_BY_SCRIPT["Any"] = "".join(LETTERS_BY_SCRIPT.values())
# English names / places must be plain ASCII: the `en` pools are full of values from other locales.
ASCII_LETTERS = "A-Za-z"

MIN_PHONE_DIGITS = 7
MAX_PHONE_DIGITS = 20
CREDITCARD_DIGIT_RANGE = (12, 19)
MAX_AGE_VALUE = 120


def letters_for(script: str, language: str) -> str:
    """Letter class for names in this script / language; non-English scripts also admit Latin, as OpenPII does."""
    if language == "en":
        return ASCII_LETTERS
    if script in ("Latn", "Any"):
        return LETTERS_BY_SCRIPT[script]
    return LETTERS_BY_SCRIPT[script] + LETTERS_BY_SCRIPT["Latn"]


def has_artifacts(text: str, patterns: Sequence[re.Pattern[str]]) -> bool:
    """True if the text carries generation leftovers that disqualify it as corpus material."""
    return any(pattern.search(text) for pattern in patterns)


def normalize_text(text: str) -> str:
    """NFC-normalize and replace the space / hyphen lookalikes that defeat literal matching."""
    return unicodedata.normalize("NFC", text).translate(NORMALIZATION_TABLE)
