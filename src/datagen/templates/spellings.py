"""Finding a value in a text under another spelling: folded views of the text, and separator-tolerant patterns.

Values written by an LLM (Privasis attributes) or annotated once only (Gretel) differ from their mentions in
separators (`Keizersgracht 123, 1015 CJ` vs a line break; en dashes, narrow spaces and corrupted control characters),
in a stray "1" after such a separator (`RG‑1874563920` for the text's `RG-874563920`), in national phone forms and in
diacritics. Searching happens on one-to-one folded views of the text, so every offset found is an offset in the
original text. `respelling_hits` is the v3 search for every other spelling of a located number.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from datetime import date, datetime
from functools import lru_cache

import phonenumbers

from ..common.dates import PARSE_DATE_FORMATS, PRIVASIS_DATE_FORMATS
from ..common.value_patterns import normalize_text
from .types import DATE_TYPE_SET, PHONE

# One-to-one folds: offsets in a view are offsets in the text.
DASH_LIKE = "‐‑‒–—−\x11"
SPACE_LIKE = "             "
_CONTROLS = "".join(chr(code) for code in range(32) if chr(code) not in "\n\t\r\x11")
MATCH_FOLD = str.maketrans({**{c: "-" for c in DASH_LIKE}, **{c: " " for c in SPACE_LIKE + _CONTROLS}})
_LATIN_RANGES = ((0x00C0, 0x024F), (0x1E00, 0x1EFF))


def _diacritic_table() -> dict[int, str]:
    table: dict[int, str] = {}
    for low, high in _LATIN_RANGES:
        for code in range(low, high + 1):
            base = unicodedata.normalize("NFKD", chr(code))[0]
            if base.isascii() and base.isalpha():
                table[code] = base
    return table


DIACRITIC_FOLD = _diacritic_table()

DATE_PARSE_FORMATS = (*PARSE_DATE_FORMATS, "%d-%b-%Y", "%d-%B-%Y", "%d %B, %Y", "%b %d %Y", "%d %b, %Y", "%d %b %y")
DATE_RENDER_FORMATS = (*PRIVASIS_DATE_FORMATS, "%d %b %Y", "%B %d %Y", "%d-%m-%Y", "%m-%d-%Y", "%Y/%m/%d")
ORDINAL_DATE_FORMATS = (
    "{day}{suffix} %B %Y", "%B {day}{suffix}, %Y", "%B {day}{suffix} %Y", "{day}{suffix} %b %Y",
    "{day}{suffix} of %B %Y", "{day}{suffix} of %B, %Y",
)
_LEADING_ZERO_RE = re.compile(r"\b0(\d)\b")
_ALNUM_RUN_RE = re.compile(r"[^\W_]+")
# Respelling hits must be whole numbers: no digit run continuing across a separator (`42102-1234567-8`) and no
# letter suffix (`721-648-392-B`).
_DIGIT_BEFORE_RE = re.compile(r"\d[ .\-/]$")
_DIGIT_AFTER_RE = re.compile(r"^[ .\-/]\d")
_LETTER_TAIL_RE = re.compile(r"^-[^\W\d_]")
TOKEN_OPENERS = ("(", "+")
_NUMERIC_DATE_RE = re.compile(r"[\d\s./\-]+")
_YEAR_FIRST_RE = re.compile(r"\d{4}")
# Up to two separator characters between any two characters of a respelled identifier.
CHAR_SEPARATOR = r"[ .\-/]{0,2}"
MIN_ID_DIGITS = 3
EXIT_PREFIX = "00"
INTERNATIONAL_PREFIXES = ("+", EXIT_PREFIX)
COUNTRY_CODE_LENGTHS = (1, 2, 3)
NATIONAL_TRUNK_PREFIX = "0"
MIN_FALLBACK_DIGITS = 7
MIN_REQUIRED_DIGITS = 6
MIN_FLEXIBLE_ALNUM = 6
STRAY_DIGIT = "1"
CENTURY_PREFIXES = ("19", "20")
YEAR_LENGTH = 4
_DIGIT_RUN_RE = re.compile(r"\d+")
# Up to three separator characters between digits: "(555) 123-4567" has ") " after the area code.
DIGIT_SEPARATOR = r"[ .\-()/]{0,3}"
# Up to six between the alphanumeric runs of an id or address: " – " and "\n   " both fit.
RUN_SEPARATOR = r"[\W_]{0,6}"


def fold(value: str) -> str:
    """The search spelling of a value or text: NFC, lookalike spaces/hyphens, dashes and controls folded."""
    return normalize_text(value).translate(MATCH_FOLD)


def ascii_view(folded: str) -> str:
    """The folded string with Latin diacritics dropped, one character per character."""
    return folded.translate(DIACRITIC_FOLD)


def unclaimed(spans: Sequence[tuple[int, int]], claimed: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """The spans overlapping none of `claimed`."""
    return [
        (start, end) for start, end in spans
        if not any(start < c_end and c_start < end for c_start, c_end in claimed)
    ]


def _ordinal_suffix(day: int) -> str:
    if 11 <= day % 100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def parse_date(value: str) -> date | None:
    """The calendar day of a date value in one of `DATE_PARSE_FORMATS`, else None."""
    for fmt in DATE_PARSE_FORMATS:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def date_variants(value: str) -> list[str]:
    """Other spellings of a date value, longest first, for the date fallback search."""
    day = parse_date(value)
    if day is None:
        return []
    variants: set[str] = set()
    for fmt in DATE_RENDER_FORMATS:
        rendered = day.strftime(fmt)
        variants.add(rendered)
        variants.add(_LEADING_ZERO_RE.sub(r"\1", rendered))
    suffix = _ordinal_suffix(day.day)
    for fmt in ORDINAL_DATE_FORMATS:
        variants.add(day.strftime(fmt.format(day=day.day, suffix=suffix)))
    variants.discard(value)
    return sorted(variants, key=lambda v: (-len(v), v))


def _stray_prefix(run: str, first: bool) -> int:
    """How many leading digits of a digit run after a separator may be a generation artifact.

    A "1" is doubled after the separator (`RG‑1874563920`), and years get their century repeated
    (`23-Apr-191967`, `30-10-202002`); the first run of a value is never touched.
    """
    if first:
        return 0
    if run.isdigit() and len(run) > YEAR_LENGTH and run[:2] in CENTURY_PREFIXES:
        return 2
    if len(run) > 1 and run[0] == STRAY_DIGIT:
        return 1
    return 0


def _digit_items(value: str) -> tuple[tuple[str, bool], ...]:
    """The digits of a value with a flag on the digits that may be a stray artifact after a separator."""
    items: list[tuple[str, bool]] = []
    for index, run in enumerate(_DIGIT_RUN_RE.findall(value)):
        optional = _stray_prefix(run, index == 0)
        items.extend((digit, position < optional) for position, digit in enumerate(run))
    return tuple(items)


def _pattern_from_items(items: Sequence[tuple[str, bool]]) -> re.Pattern[str] | None:
    required = sum(1 for _, optional in items if not optional)
    if len(items) < MIN_FALLBACK_DIGITS or required < MIN_REQUIRED_DIGITS:
        return None
    pieces: list[str] = []
    for index, (digit, optional) in enumerate(items):
        separator = "" if index == len(items) - 1 else DIGIT_SEPARATOR
        pieces.append(f"(?:{digit}{separator})?" if optional else digit + separator)
    return re.compile(rf"(?<!\d)[+(]?{''.join(pieces)}(?!\d)")


def _national_patterns(items: Sequence[tuple[str, bool]], skip: int) -> list[re.Pattern[str] | None]:
    """A phone's national number after its first `skip` digits, without and with a trunk "0"."""
    national = items[skip:]
    return [_pattern_from_items(national), _pattern_from_items(((NATIONAL_TRUNK_PREFIX, False), *national))]


@lru_cache(maxsize=100_000)
def digit_pattern(value: str) -> re.Pattern[str] | None:
    """A separator-tolerant regex over the digits of a value; a stray "1" after a separator is optional."""
    return _pattern_from_items(_digit_items(value))


@lru_cache(maxsize=100_000)
def phone_patterns(value: str) -> tuple[re.Pattern[str], ...]:
    """The full number, then its national forms: country code dropped, with and without a trunk "0"."""
    items = _digit_items(value)
    patterns = [_pattern_from_items(items)]
    if value.lstrip().startswith(INTERNATIONAL_PREFIXES):
        for skip in COUNTRY_CODE_LENGTHS:
            patterns.extend(_national_patterns(items, skip))
    return tuple(pattern for pattern in patterns if pattern is not None)


@lru_cache(maxsize=100_000)
def flexible_pattern(value: str, ignore_case: bool) -> re.Pattern[str] | None:
    """The value's alphanumeric runs in order, short separators between them, a leading stray "1" optional."""
    runs = _ALNUM_RUN_RE.findall(value)
    if sum(len(run) for run in runs) < MIN_FLEXIBLE_ALNUM:
        return None
    pieces = []
    for index, run in enumerate(runs):
        optional = _stray_prefix(run, index == 0)
        pieces.append("".join(f"{re.escape(c)}?" for c in run[:optional]) + re.escape(run[optional:]))
    body = RUN_SEPARATOR.join(pieces)
    return re.compile(rf"(?<![^\W_]){body}(?![^\W_])", re.IGNORECASE if ignore_case else 0)


def _calling_code_digits(value: str) -> int:
    """How many leading digits of an international phone value are its `00` prefix and calling code; 0 if unknown."""
    stripped = value.lstrip()
    if not stripped.startswith(INTERNATIONAL_PREFIXES):
        return 0
    exit_digits = len(EXIT_PREFIX) if stripped.startswith(EXIT_PREFIX) else 0
    digits = "".join(_DIGIT_RUN_RE.findall(stripped))[exit_digits:]
    try:
        number = phonenumbers.parse(f"+{digits}", None)
    except phonenumbers.NumberParseException:
        return 0
    return exit_digits + len(str(number.country_code))


@lru_cache(maxsize=100_000)
def _phone_respellings(value: str) -> tuple[re.Pattern[str], ...]:
    """The full number, then (calling code known) its national forms with and without a trunk "0".

    Unlike `phone_patterns`, the calling code is read with `phonenumbers` instead of trying 1-3 digits, since a
    wrong cut (`+91-98765-43210` -> `876-543-210`) finds other numbers once every spelling is masked.
    """
    items = _digit_items(value)
    patterns = [_pattern_from_items(items)]
    if skip := _calling_code_digits(value):
        patterns.extend(_national_patterns(items, skip))
    return tuple(pattern for pattern in patterns if pattern is not None)


@lru_cache(maxsize=100_000)
def _date_respellings(value: str) -> tuple[re.Pattern[str], ...]:
    """Other renderings of a date, then its digit run.

    When day and month could swap (both 12 or less), numeric renderings that do not start with the year are left
    out: `05-12-2023` may be another date.
    """
    day = parse_date(value)
    variants = date_variants(value)
    if day is not None and day.day <= 12 and day.day != day.month:
        variants = [variant for variant in variants
                    if not _NUMERIC_DATE_RE.fullmatch(variant) or _YEAR_FIRST_RE.match(variant)]
    patterns = [re.compile(rf"(?<![^\W_]){re.escape(variant)}(?![^\W_])") for variant in variants]
    digits = digit_pattern(value)
    return (*patterns, digits) if digits is not None else tuple(patterns)


@lru_cache(maxsize=100_000)
def _spaced_id_pattern(value: str) -> re.Pattern[str] | None:
    """An identifier's letters and digits in order with up to two separator characters between any two of them, so
    a value stored without separators (`EJ8392745`) still finds `EJ 839 2745`."""
    chars = [char for char in value if char.isalnum()]
    if len(chars) < MIN_FLEXIBLE_ALNUM:
        return None
    body = CHAR_SEPARATOR.join(re.escape(char) for char in chars)
    return re.compile(rf"(?<![^\W_]){body}(?![^\W_])", re.IGNORECASE)


@lru_cache(maxsize=100_000)
def _id_respellings(value: str) -> tuple[re.Pattern[str], ...]:
    """An identifier's alphanumeric runs with short separators between them, then any character split; its bare
    digit run only when it has no letters, so `BN1234567` never matches the `1234567` inside another number.

    A value with fewer than `MIN_ID_DIGITS` digits is no identifier to respell (`[Redacted for privacy]` filed as
    an id would take every "Redacted for Privacy").
    """
    if sum(char.isdigit() for char in value) < MIN_ID_DIGITS:
        return ()
    flexible = flexible_pattern(value, True)
    spaced = _spaced_id_pattern(value)
    digits = None if any(char.isalpha() for char in value) else digit_pattern(value)
    return tuple(pattern for pattern in (flexible, spaced, digits) if pattern is not None)


def respelling_patterns(value: str, type_name: str) -> tuple[re.Pattern[str], ...]:
    """The patterns every spelling of a located number is searched with in v3, by its template type."""
    if type_name == PHONE:
        return _phone_respellings(value)
    if type_name in DATE_TYPE_SET:
        return _date_respellings(value)
    return _id_respellings(value)


def _whole_number(view: str, start: int, end: int) -> bool:
    """A hit that stands alone: nothing alphanumeric glued on, no digit run continuing across a separator
    (`CNIC 42102-1234567-8`), no `-B` suffix (`SIM No. 721-648-392-B`). A hit opening with `(` or `+` starts a
    token of its own, so `12345678 (1234-5678)` holds two."""
    before, after = view[max(0, start - 2):start], view[end:end + 2]
    if before[-1:].isalnum() or after[:1].isalnum():
        return False
    continued = view[start:start + 1] not in TOKEN_OPENERS and _DIGIT_BEFORE_RE.search(before)
    return not (continued or _DIGIT_AFTER_RE.match(after) or _LETTER_TAIL_RE.match(after))


def respelling_hits(view: str, value: str, type_name: str, claimed: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """The whole-number hits of every respelling pattern outside `claimed`, all patterns unioned (an earlier
    pattern wins an overlap), in text order."""
    taken = list(claimed)
    hits: list[tuple[int, int]] = []
    for pattern in respelling_patterns(value, type_name):
        for start, end in unclaimed([_closed(view, *match.span()) for match in pattern.finditer(view)], taken):
            if _whole_number(view, start, end):
                hits.append((start, end))
                taken.append((start, end))
    return sorted(hits)


def _closed(view: str, start: int, end: int) -> tuple[int, int]:
    """A digit-pattern hit without an opening bracket it does not close: `(0809 476 8392)` masks as `(<PHONE>)`."""
    if view.startswith("(", start) and ")" not in view[start:end]:
        return start + 1, end
    return start, end
