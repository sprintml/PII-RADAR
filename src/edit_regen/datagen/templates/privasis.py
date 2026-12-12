"""Privasis-Zero rows -> template rows: attribute values located by search, every row exported.

The corpus carries no offsets, so each classified attribute value is searched in the normalized record
text. Unlike `openpii_corpus.privasis.templatize` nothing is rejected: what cannot be found is reported in
`unlocated`, and the row is flagged as a possible leak only when the miss is of a kind that can hide
behind a respelling (an id, phone, address, e-mail or birthdate; not a name that is simply absent).

Attribute values are LLM output with systematic quirks the matching absorbs: separators differ from the
record (`Keizersgracht 123, 1015 CJ` vs a line break; en dashes, narrow spaces and corrupted control
characters), a stray "1" often follows such a separator (`RG‑1874563920` for the record's
`RG-874563920`), phones appear in national form, and diacritics drift. Searching happens on one-to-one
folded views of the text, so every offset found is an offset in the original text.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from functools import lru_cache

import phonenumbers

from ..common.dates import PARSE_DATE_FORMATS, PRIVASIS_DATE_FORMATS
from ..common.labels import ARTIFACT_PATTERNS
from ..common.text import find_all
from ..common.value_patterns import EMAIL_RE, has_artifacts, normalize_text
from ..openpii_corpus.privasis import ParsedRow, _age_in_context, _dob_in_context, parse_rows
from .render import Slot, TemplateRow, render
from .types import (
    ADDRESS,
    ADDRESS_TYPES,
    CREDIT_CARD,
    DATE,
    DOB,
    DRIVER_LICENSE,
    EMAIL,
    FULL_NAME,
    GIVEN_NAME,
    KEPT_AGE,
    NAME_TYPE_SET,
    NATIONAL_ID,
    ORGANIZATION_STEMS,
    PASSPORT,
    PHONE,
    RESPELLED_KEPT_LABELS,
    RESPELLED_TYPES,
    SURNAME,
    TAX_ID,
    TEMPLATE_VERSION,
    TEMPLATE_VERSION_V2,
    TEMPLATE_VERSION_V3,
    THING_STEMS,
    KeyClass,
    classify_key,
    promoted_type,
)

SOURCE_PRIVASIS = "privasis"
PRIVASIS_LANGUAGE = "en"
PRIVASIS_SCRIPT = "Latin"
SECTION_ATTRIBUTES_PROFILE = "attributes.profile"
SECTION_ATTRIBUTES_EVENT = "attributes.event"
SECTION_PROFILE = "profile"
ATTRIBUTE_SECTIONS = frozenset({SECTION_ATTRIBUTES_PROFILE, SECTION_ATTRIBUTES_EVENT})
SUBJECT_PERSONA = 1
OTHER_PERSONA = 0
ID_TYPE_KEY = "id_type"
EMAIL_SWEEP_LABEL = "email_regex"
MAX_SCALAR_DEPTH = 3
MIN_VALUE_LENGTH = 2
# Values hit more often than this per row are tallied by key for review; they are still all masked.
MANY_HITS = 32
PARSE_FAILURE_KEY = "<parse>"
ID_TYPES = frozenset({NATIONAL_ID, PASSPORT, DRIVER_LICENSE, TAX_ID, CREDIT_CARD})
DATE_TYPES = frozenset({DOB, DATE})
ADDRESS_TYPE_SET = frozenset(ADDRESS_TYPES)
# Values that spell a name inside them; they are located before the names so `.` / `@` boundaries hold.
NAME_BEARING_TYPES = frozenset({EMAIL, ADDRESS})
NAME_ORDER = (FULL_NAME, GIVEN_NAME, SURNAME)
# Misses of these types may hide behind a respelling; a missing name or date is usually just absent.
LEAK_TYPES = frozenset({EMAIL, PHONE, DOB, *ID_TYPES, *ADDRESS_TYPES})
NULL_VALUES = frozenset(
    ("none", "n/a", "na", "null", "unknown", "not provided", "not applicable", "not specified", "not available",
     "tbd", "tba", "-", "--", "—")
)
FUNCTION_WORD_NAMES = frozenset("He No Me We So An In On Or Do Be By At As If Up Us It Is To Of Am Go My".split())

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
_YEAR_RE = re.compile(r"(?<!\d)(1[89]\d\d|20\d\d)(?!\d)")
_ALNUM_RUN_RE = re.compile(r"[^\W_]+")
_ADDRESS_SPLIT_RE = re.compile(r"[,;\n]+")
_DATE_RANGE_RE = re.compile(r"\s*(?:[,;]|\s+to\s+|\s+and\s+|\s[–—-]\s)\s*")
_TIME_SUFFIX_RE = re.compile(r"(?:\s+(?:at\s+)?\d{1,2}:\d{2}|T\d{2}:\d{2}).*$")
_PHONE_LIST_RE = re.compile(r"\s*(?:[,;/]|\s+or\s+)\s*")
_EXTENSION_RE = re.compile(r"\s*(?:ext\.?|extension|x)\s*\d+\s*$", re.IGNORECASE)
# A bracketed note with a letter in it (`+250 788 123 456 (serivisi z’abakiriya)`); an area code `(415)` stays.
_PHONE_NOTE_RE = re.compile(r"\([^()]*[^\W\d_][^()]*\)")
# v3: a bracketed note ends a number. The text before the first note is searched as v2 searched the whole value,
# labels and perturbed spellings included (`Helpline 0809-555-1234`, `+855 f23 f456 f789`, which only the digit
# fallback finds); the text after a note is searched only where it reads as another number (`| +46 70 482 1937`),
# not as note prose (`– reference N-462839`, `– International line active 01 September 2021`). A piece needs this
# many digits either way: shorter ones are no phone (`C-14` for a prison cell, `true` under `no_phone`).
MIN_PHONE_DIGITS = 7
PHONE_PIECE_EDGE = " |·•:"
# A calling code written just before a phone slot that starts at the national number: `+1-415-742-9385`.
_CALLING_CODE_BEFORE_RE = re.compile(r"\+\d{1,3}[ .\-]?$")
CALLING_CODE_WINDOW = 5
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
_NAME_HEAD_SPLIT_RE = re.compile(r"[,;(\[]|\s[–—-]\s")
EXIT_PREFIX = "00"
INTERNATIONAL_PREFIXES = ("+", EXIT_PREFIX)
COUNTRY_CODE_LENGTHS = (1, 2, 3)
NATIONAL_TRUNK_PREFIX = "0"
MIN_FALLBACK_DIGITS = 7
MIN_REQUIRED_DIGITS = 6
MIN_FLEXIBLE_ALNUM = 6
MIN_ADDRESS_COMPONENT = 5
# "2023" alone is a year, not a date; a month name with a year still counts.
MIN_DATE_DIGITS = 5
STRAY_DIGIT = "1"
CENTURY_PREFIXES = ("19", "20")
YEAR_LENGTH = 4
_DIGIT_RUN_RE = re.compile(r"\d+")
# Up to three separator characters between digits: "(555) 123-4567" has ") " after the area code.
DIGIT_SEPARATOR = r"[ .\-()/]{0,3}"
# Up to six between the alphanumeric runs of an id or address: " – " and "\n   " both fit.
RUN_SEPARATOR = r"[\W_]{0,6}"
# Tokens that never stand alone as a name part when derived from a full name.
NAME_PART_STOPWORDS = frozenset(
    "the and of or with from family mr mrs ms miss mx dr prof sir dame lord lady rev fr jr sr ii iii iv md phd "
    "esq mba rn dds do jd llb llm ba bs bsc ma msc van von de der den del della di da la le du des bin ibn al "
    "y e".split()
)
NAME_PARTICLES = frozenset("van von de der den del della di da la le du des bin ibn al y e".split())
# A multi-word value ending in one of these is a place, an organization or a thing, not a person.
NON_PERSON_TAIL = frozenset(
    (*ORGANIZATION_STEMS, *THING_STEMS,
     *"gala retreat marathon fund initiative summit expo fair league cup race run walk centre center institute shelter "
     "academy society association council committee board trust temple mosque park garden tower plaza mall hall "
     "arena stadium theatre theater museum gallery library studio lab laboratory ward wing division office bureau "
     "service services solutions systems technologies ltd inc llc gmbh co corp corporation limited plc sa bv ag "
     "pty pvt industries enterprises partners associates consulting holdings capital ventures media press news "
     "times journal magazine radio tv law regulation guideline street road avenue lane drive boulevard square "
     "house building apartment suite floor room city town village district province state country".split())
)
MAX_PERSON_NAME_TOKENS = 4
MAX_PERSON_NAME_LENGTH = 48
_NAME_STRIP = ".,;:()[]\"'’"


@dataclass(frozen=True)
class Candidate:
    """One attribute value to search for, with the class its key resolved to.

    `value` is the folded search string; `parent` is the value a derived candidate (a name part) was
    made from, and locating a derived candidate also counts as locating its parent.
    """

    key: str
    section: str
    value: str
    key_class: KeyClass
    persona: int
    derived: bool = False
    parent: str = ""

    @property
    def masked(self) -> bool:
        return self.key_class.masked

    @property
    def type(self) -> str | None:
        return self.key_class.type


@dataclass
class Diagnostics:
    """Per-row bookkeeping the shard stats aggregate."""

    mapped_keys: Counter[str] = field(default_factory=Counter)
    unmapped_keys: Counter[str] = field(default_factory=Counter)
    many_hit_keys: Counter[str] = field(default_factory=Counter)
    artifact: bool = False
    parse_failed: bool = False


def fold(value: str) -> str:
    """The search spelling of a value or text: NFC, lookalike spaces/hyphens, dashes and controls folded."""
    return normalize_text(value).translate(MATCH_FOLD)


def ascii_view(folded: str) -> str:
    """The folded string with Latin diacritics dropped, one character per character."""
    return folded.translate(DIACRITIC_FOLD)


def iter_scalars(key: str, raw: object, depth: int = 0) -> Iterator[tuple[str, str]]:
    """Flatten one attribute value into `(key, text)` pairs; nested dicts contribute their own keys."""
    if raw is None or isinstance(raw, bool):
        return
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped:
            yield key, stripped
        return
    if isinstance(raw, (int, float)):
        yield key, str(raw)
        return
    if depth >= MAX_SCALAR_DEPTH:
        return
    if isinstance(raw, list):
        for item in raw:
            yield from iter_scalars(key, item, depth + 1)
    elif isinstance(raw, dict):
        for child_key, item in raw.items():
            yield from iter_scalars(str(child_key), item, depth + 1)


def _plausible_name(value: str) -> bool:
    return any(char.isupper() for char in value) and not value.isdigit()


def _name_token_ok(token: str) -> bool:
    bare = token.replace(".", "").replace("'", "").replace("’", "").replace("-", "")
    if token.lower() in NAME_PARTICLES:
        return True
    return bool(bare) and bare.isalpha() and token[0].isupper() and not (bare.isupper() and len(bare) > 3)


def looks_like_person_name(value: str) -> bool:
    """Shape test for values under a loose `*_name` key: 2-4 capitalized words, no digits, not a place tail."""
    tokens = value.split()
    if not 2 <= len(tokens) <= MAX_PERSON_NAME_TOKENS or len(value) > MAX_PERSON_NAME_LENGTH:
        return False
    if any(char.isdigit() for char in value) or tokens[-1].lower().strip(".,") in NON_PERSON_TAIL:
        return False
    return all(_name_token_ok(token) for token in tokens)


def name_head(value: str) -> str:
    """The part of a descriptive person value before the first comma, bracket or dash clause."""
    return _NAME_HEAD_SPLIT_RE.split(value, maxsplit=1)[0].strip()


def _ordinal_suffix(day: int) -> str:
    if 11 <= day % 100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def _parse_date(value: str) -> date | None:
    for fmt in DATE_PARSE_FORMATS:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def date_variants(value: str) -> list[str]:
    """Other spellings of a date value, longest first, for the date fallback search."""
    day = _parse_date(value)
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
            national = items[skip:]
            patterns.append(_pattern_from_items(national))
            patterns.append(_pattern_from_items(((NATIONAL_TRUNK_PREFIX, False), *national)))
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
        national = items[skip:]
        patterns.append(_pattern_from_items(national))
        patterns.append(_pattern_from_items(((NATIONAL_TRUNK_PREFIX, False), *national)))
    return tuple(pattern for pattern in patterns if pattern is not None)


@lru_cache(maxsize=100_000)
def _date_respellings(value: str) -> tuple[re.Pattern[str], ...]:
    """Other renderings of a date, then its digit run.

    When day and month could swap (both 12 or less), numeric renderings that do not start with the year are left
    out: `05-12-2023` may be another date.
    """
    day = _parse_date(value)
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
    if type_name in DATE_TYPES:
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
        for start, end in _unclaimed([_closed(view, *match.span()) for match in pattern.finditer(view)], taken):
            if _whole_number(view, start, end):
                hits.append((start, end))
                taken.append((start, end))
    return sorted(hits)


def _closed(view: str, start: int, end: int) -> tuple[int, int]:
    """A digit-pattern hit without an opening bracket it does not close: `(0809 476 8392)` masks as `(<PHONE>)`."""
    if view.startswith("(", start) and ")" not in view[start:end]:
        return start + 1, end
    return start, end


def _sections(parsed: ParsedRow) -> tuple[tuple[str, Mapping[str, object]], ...]:
    return (
        (SECTION_ATTRIBUTES_PROFILE, parsed.attributes_profile),
        (SECTION_ATTRIBUTES_EVENT, parsed.attributes_event),
        (SECTION_PROFILE, parsed.profile),
    )


def _subject_values(parsed: ParsedRow) -> frozenset[str]:
    values: set[str] = set()
    for mapping in (parsed.attributes_profile, parsed.profile):
        for key, raw in mapping.items():
            values.update(fold(value) for _, value in iter_scalars(str(key), raw))
    return frozenset(values)


def _clean_name_part(token: str) -> str | None:
    bare = token.strip(_NAME_STRIP)
    if len(bare) < MIN_VALUE_LENGTH or bare.lower() in NAME_PART_STOPWORDS or not bare[0].isupper():
        return None
    if any(char.isdigit() for char in bare) or (bare.isupper() and len(bare) <= 3):
        return None
    return bare


def _derived_name_parts(candidate: Candidate) -> Iterator[Candidate]:
    """Given name and surname of a full-name value, so a standalone "Ms. Korhonen" still gets a span."""
    parts = [part for part in (_clean_name_part(token) for token in candidate.value.split()) if part]
    if len(parts) < 2:
        return
    for part, type_name in ((parts[0], GIVEN_NAME), (parts[-1], SURNAME)):
        if part not in FUNCTION_WORD_NAMES:
            yield Candidate(candidate.key, candidate.section, part, KeyClass(type=type_name), candidate.persona,
                            derived=True, parent=candidate.value)


def _search_value(key_class: KeyClass, value: str) -> str | None:
    """The string to search for a classified value, or None when the value should not be searched."""
    if len(value) < MIN_VALUE_LENGTH or value.lower() in NULL_VALUES or not any(c.isalnum() for c in value):
        return None
    if key_class.type in DATE_TYPES:
        digits = sum(char.isdigit() for char in value)
        if digits < MIN_DATE_DIGITS and not (digits >= YEAR_LENGTH and any(char.isalpha() for char in value)):
            return None
    if key_class.type not in NAME_TYPE_SET:
        return value
    if key_class.loose:
        return value if looks_like_person_name(value) else None
    if not _plausible_name(value):
        return None
    if key_class.type == FULL_NAME:
        head = name_head(value)
        return head if head != value and looks_like_person_name(head) else value
    bare = value.strip(_NAME_STRIP)
    if sum(char.isalpha() for char in bare) < MIN_VALUE_LENGTH or bare in FUNCTION_WORD_NAMES:
        return None
    return bare


def _digit_count(text: str) -> int:
    return sum(char.isdigit() for char in text)


def _phone_pieces(text: str) -> list[str]:
    """List items of a phone value, extensions dropped."""
    return [piece for raw in _PHONE_LIST_RE.split(text.strip()) if (piece := _EXTENSION_RE.sub("", raw).strip())]


def _phone_numbers(value: str) -> list[str]:
    """The pieces of a phone value v3 searches (see `MIN_PHONE_DIGITS`)."""
    head, *tails = _PHONE_NOTE_RE.split(value)
    numbers = [piece for piece in _phone_pieces(head) if _digit_count(piece) >= MIN_PHONE_DIGITS]
    for tail in tails:
        for piece in _phone_pieces(tail):
            number = piece.strip(PHONE_PIECE_EDGE)
            letters = sum(char.isalpha() for char in number)
            if _digit_count(number) >= MIN_PHONE_DIGITS and letters <= _digit_count(number):
                numbers.append(number)
    return numbers


def _split_value(key_class: KeyClass, value: str, *, strip_notes: bool = False) -> list[str]:
    """Lists and ranges of dates or phones are searched item by item, times and extensions dropped.

    A comma splits a date list only when every piece is a full date on its own, so "July 20, 2023" stays
    whole while "2023-02-14, 2023-04-11" splits. With `strip_notes` (v3) a phone value is cut at its bracketed
    notes, so the bare numbers are what gets searched and the notes stay text (`_phone_numbers`).
    """
    if key_class.type in DATE_TYPES:
        pieces = [_TIME_SUFFIX_RE.sub("", piece).strip() for piece in _DATE_RANGE_RE.split(value)]
        candidates = [piece for piece in pieces if sum(c.isdigit() for c in piece) >= MIN_DATE_DIGITS]
        return candidates if len(candidates) == len(pieces) and len(pieces) > 1 else [_TIME_SUFFIX_RE.sub("", value).strip()]
    if key_class.type == PHONE:
        if strip_notes:
            return _phone_numbers(value)
        pieces = [_EXTENSION_RE.sub("", piece).strip() for piece in _PHONE_LIST_RE.split(value.strip())]
        return [piece for piece in pieces if piece] or [value]
    return [value]


def collect_candidates(parsed: ParsedRow, diagnostics: Diagnostics, *, strip_notes: bool = False) -> list[Candidate]:
    """Every classified attribute value, one candidate per distinct value string by type precedence."""
    id_type = str(parsed.attributes_profile.get(ID_TYPE_KEY) or parsed.profile.get(ID_TYPE_KEY) or "")
    subject_values = _subject_values(parsed)
    best_by_value: dict[str, Candidate] = {}
    for section, mapping in _sections(parsed):
        for key, raw in mapping.items():
            for child_key, raw_value in iter_scalars(str(key), raw):
                key_class = classify_key(child_key, id_type=id_type)
                if key_class is None:
                    diagnostics.unmapped_keys[child_key] += 1
                    continue
                diagnostics.mapped_keys[child_key] += 1
                for piece in _split_value(key_class, fold(raw_value).strip(), strip_notes=strip_notes):
                    value = _search_value(key_class, piece)
                    if value is None:
                        continue
                    persona = SUBJECT_PERSONA if value in subject_values else OTHER_PERSONA
                    candidate = Candidate(child_key, section, value, key_class, persona)
                    existing = best_by_value.get(value)
                    if existing is None or candidate.key_class.rank < existing.key_class.rank:
                        best_by_value[value] = candidate
    for candidate in list(best_by_value.values()):
        if candidate.type == FULL_NAME and not candidate.key_class.loose:
            for part in _derived_name_parts(candidate):
                best_by_value.setdefault(part.value, part)
    return list(best_by_value.values())


def _longest_first(candidates: Sequence[Candidate]) -> list[Candidate]:
    return sorted(candidates, key=lambda c: (-len(c.value), c.value))


def _phases(candidates: Sequence[Candidate]) -> tuple[list[list[Candidate]], list[Candidate]]:
    """Search order: name-bearing values, other listed types, names (full, given, surname); then kept kinds."""
    name_bearing = [c for c in candidates if c.masked and c.type in NAME_BEARING_TYPES]
    other_masked = [c for c in candidates if c.masked and c.type not in NAME_BEARING_TYPES and c.type not in NAME_TYPE_SET]
    names = [[c for c in candidates if c.type == name_type] for name_type in NAME_ORDER]
    # Kept kinds come last: a handle spelling the subject's full name must not shadow the name.
    kept = [c for c in candidates if not c.masked]
    masked_phases = [_longest_first(name_bearing), _longest_first(other_masked), *[_longest_first(g) for g in names]]
    return masked_phases, _longest_first(kept)


@dataclass
class Located:
    slots: list[Slot]
    unlocated: list[Candidate]
    hits_by_key: Counter[str]


def _unclaimed(spans: Sequence[tuple[int, int]], claimed: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    return [
        (start, end) for start, end in spans
        if not any(start < c_end and c_start < end for c_start, c_end in claimed)
    ]


@lru_cache(maxsize=100_000)
def _digit_bounded(value: str) -> re.Pattern[str]:
    """A date literal bounded by non-digits only, so `2022-09-08T14:27` still yields the date."""
    return re.compile(rf"(?<!\d){re.escape(value)}(?!\d)")


def _first_hits(view: str, patterns: Sequence[re.Pattern[str] | None], claimed: list[tuple[int, int]]) -> list[tuple[int, int]]:
    for pattern in patterns:
        if pattern is None:
            continue
        hits = _unclaimed([match.span() for match in pattern.finditer(view)], claimed)
        if hits:
            return hits
    return []


def _fallback_hits(view: str, plain: str, candidate: Candidate, claimed: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Second-chance search for one candidate: `view` keeps diacritics, `plain` has them dropped."""
    if candidate.type == PHONE:
        return _first_hits(view, phone_patterns(candidate.value), claimed)
    if candidate.type in ID_TYPES:
        return _first_hits(view, [flexible_pattern(candidate.value, True), digit_pattern(candidate.value)], claimed)
    if candidate.type == EMAIL:
        return _first_hits(view, [flexible_pattern(candidate.value, True)], claimed)
    if candidate.type in DATE_TYPES:
        for variant in date_variants(candidate.value):
            hits = find_all(view, variant, claimed, require_boundary=True)
            if hits:
                return hits
        return _first_hits(view, [digit_pattern(candidate.value)], claimed)
    if candidate.type in NAME_TYPE_SET:
        return find_all(plain, ascii_view(candidate.value), claimed, require_boundary=True)
    if candidate.type in ADDRESS_TYPE_SET:
        folded = ascii_view(candidate.value)
        hits = _first_hits(plain, [flexible_pattern(folded, False)], claimed)
        if hits or candidate.type != ADDRESS:
            return hits
        components = [
            part.strip(" .") for part in _ADDRESS_SPLIT_RE.split(folded)
            if len(part.strip(" .")) >= MIN_ADDRESS_COMPONENT and any(char.isalpha() for char in part)
        ]
        for component in sorted(components, key=len, reverse=True):
            hits.extend(find_all(plain, component, [*claimed, *hits], require_boundary=True))
        return hits
    return []


def _respelled(candidate: Candidate, birth_date_ids: set[int]) -> bool:
    """Whether v3 masks every spelling of the candidate: a listed number type, a bare `date` already read as a
    birth date, or a kept identifier rendered as a placeholder."""
    if candidate.masked:
        return candidate.type in RESPELLED_TYPES or id(candidate) in birth_date_ids
    return candidate.key_class.kept_label in RESPELLED_KEPT_LABELS


def _with_calling_codes(view: str, slots: Sequence[Slot]) -> list[Slot]:
    """PHONE slots that start at the national number right after a `+CC` prefix, widened over the prefix, so
    `+1-415-742-9385` found as its national form `415-742-9385` does not leave `+1-` behind."""
    widened: list[Slot] = []
    for slot in slots:
        if slot.kept or slot.type != PHONE or view.startswith("+", slot.start):
            widened.append(slot)
            continue
        window_start = max(0, slot.start - CALLING_CODE_WINDOW)
        match = _CALLING_CODE_BEFORE_RE.search(view[window_start:slot.start])
        start = window_start + match.start() if match else slot.start
        free = not any(other.start < slot.start and other.end > start for other in slots if other is not slot)
        glued = start > 0 and (view[start - 1].isalnum() or view[start - 1] == "+")
        widened.append(replace(slot, start=start) if match and free and not glued else slot)
    return widened


def locate(text: str, candidates: Sequence[Candidate], *, respell: bool = False) -> Located:
    """Find every occurrence of every candidate, claiming regions so nested values are consumed once.

    With `respell` (v3) a final pass adds every other spelling of each number (`RESPELLED_TYPES` and the kept
    identifier labels) on regions still unclaimed, after `unlocated` is fixed, so it only ever adds slots.
    """
    view = text.translate(MATCH_FOLD)
    plain = ascii_view(view)
    claimed: list[tuple[int, int]] = []
    slots: list[Slot] = []
    hits_by_key: Counter[str] = Counter()
    located_ids: set[int] = set()
    birth_date_ids: set[int] = set()

    def take(candidate: Candidate, hits: Sequence[tuple[int, int]], type_override: str | None = None) -> None:
        for start, end in hits:
            claimed.append((start, end))
            if candidate.masked:
                type_name = type_override or candidate.type or ""
                if type_override is None and candidate.key_class.dob_by_context and _dob_in_context(text, start):
                    type_name = DOB
                if type_name == DOB:
                    birth_date_ids.add(id(candidate))
                slots.append(Slot(start=start, end=end, type=type_name, source_label=candidate.key,
                                  persona=candidate.persona))
            else:
                slots.append(Slot(start=start, end=end, type=candidate.key_class.kept_label or "",
                                  source_label=candidate.key, persona=candidate.persona, kept=True))
        if hits:
            located_ids.add(id(candidate))
            hits_by_key[candidate.key] += len(hits)

    def literal_hits(candidate: Candidate, region_claimed: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if candidate.type in DATE_TYPES:
            return _first_hits(view, [_digit_bounded(candidate.value)], region_claimed)
        return find_all(view, candidate.value, region_claimed, require_boundary=True)

    masked_phases, kept_phase = _phases(candidates)
    # Fallbacks run per phase so a respelled address still wins over the city literal searched later. A
    # value found only inside regions already claimed (the same id under two keys) counts as located.
    for phase in masked_phases:
        for candidate in phase:
            hits = literal_hits(candidate, claimed)
            take(candidate, hits)
            if not hits and literal_hits(candidate, []):
                located_ids.add(id(candidate))
        for candidate in [c for c in phase if id(c) not in located_ids]:
            hits = _fallback_hits(view, plain, candidate, claimed)
            take(candidate, hits)
            if not hits and _fallback_hits(view, plain, candidate, []):
                located_ids.add(id(candidate))
    for candidate in kept_phase:
        hits = find_all(view, candidate.value, claimed, require_boundary=True)
        if candidate.key_class.kept_label == KEPT_AGE:
            hits = [hit for hit in hits if _age_in_context(text, hit[0])]
        take(candidate, hits)
    for start, end in _unclaimed([match.span() for match in EMAIL_RE.finditer(view)], claimed):
        claimed.append((start, end))
        slots.append(Slot(start=start, end=end, type=EMAIL, source_label=EMAIL_SWEEP_LABEL, persona=OTHER_PERSONA))
    located_parents = {c.parent for c in candidates if id(c) in located_ids and c.parent}
    located_texts = [plain[slot.start:slot.end] for slot in slots if not slot.kept]
    unlocated = [
        c for c in candidates
        if c.masked and not c.derived and c.section in ATTRIBUTE_SECTIONS and id(c) not in located_ids
        and c.value not in located_parents and not _covered(ascii_view(c.value), located_texts)
    ]
    if respell:
        for candidate in _longest_first([c for c in candidates if _respelled(c, birth_date_ids)]):
            # A bare `date` qualifies only once read as a birth date, so its other spellings are birth dates too.
            type_name = DOB if candidate.masked and candidate.type not in RESPELLED_TYPES else None
            search_type = type_name or candidate.type or str(candidate.key_class.kept_label)
            take(candidate, respelling_hits(view, candidate.value, search_type, claimed), type_override=type_name)
        slots = _with_calling_codes(view, slots)
    return Located(slots=slots, unlocated=unlocated, hits_by_key=hits_by_key)


def _covered(value: str, located_texts: Sequence[str]) -> bool:
    """A value masked as a whole word inside a larger masked value (a city in an address) is not missing."""
    pattern = re.compile(rf"(?<![^\W_]){re.escape(value)}(?![^\W_])")
    return any(pattern.search(located) for located in located_texts)


def _is_leak(candidate: Candidate, view: str) -> bool:
    """Whether an unlocated candidate could still be hiding in the text under another spelling."""
    if candidate.type in LEAK_TYPES:
        return True
    if candidate.type == DATE:
        return any(year in view for year in _YEAR_RE.findall(candidate.value))
    return False


def promote(slot: Slot) -> Slot:
    """A kept slot whose label v2 masks, as a placeholder slot under the same key; any other slot unchanged."""
    type_name = promoted_type(slot.type, slot.source_label) if slot.kept else None
    return slot if type_name is None else replace(slot, type=type_name, kept=False)


def _leak_row(row: Mapping[str, object], row_idx: int, text: str) -> TemplateRow:
    return TemplateRow(
        source=SOURCE_PRIVASIS, source_id=str(row.get("id", row_idx)), row_idx=row_idx,
        language=PRIVASIS_LANGUAGE, script=PRIVASIS_SCRIPT, template=text,
        unlocated=({"key": PARSE_FAILURE_KEY, "type": "", "value": ""},), possible_leak=True,
    )


def templatize_privasis(
    row: Mapping[str, object], row_idx: int, *, version: int = TEMPLATE_VERSION
) -> tuple[TemplateRow, Diagnostics]:
    """One corpus row to a template row; never rejects, a JSON failure yields an unmasked flagged row.

    From v2 on, the kept labels in `PROMOTED_TYPE_BY_KEPT_LABEL` are rendered as placeholders (v1 keeps them
    verbatim); from v3 on, every spelling of a located number is masked and phone notes are cut before searching.
    """
    respell = version >= TEMPLATE_VERSION_V3
    promotes = version >= TEMPLATE_VERSION_V2
    diagnostics = Diagnostics()
    text = normalize_text(str(row.get("record") or ""))
    diagnostics.artifact = has_artifacts(text, ARTIFACT_PATTERNS)
    parsed_rows = parse_rows([{**row, "corpus_row_idx": row_idx}])
    if not parsed_rows:
        diagnostics.parse_failed = True
        return _leak_row(row, row_idx, text), diagnostics
    parsed = parsed_rows[0]
    candidates = collect_candidates(parsed, diagnostics, strip_notes=respell)
    located = locate(text, candidates, respell=respell)
    for key, hits in located.hits_by_key.items():
        if hits > MANY_HITS:
            diagnostics.many_hit_keys[key] += 1
    rendered = render(text, [promote(slot) for slot in located.slots] if promotes else located.slots)
    ordered = sorted(located.unlocated, key=lambda c: (c.key, c.value))
    view = text.translate(MATCH_FOLD)
    template_row = TemplateRow(
        source=SOURCE_PRIVASIS,
        source_id=parsed.source_id,
        row_idx=row_idx,
        language=PRIVASIS_LANGUAGE,
        script=PRIVASIS_SCRIPT,
        template=rendered.template,
        spans=rendered.spans,
        kept_pii=rendered.kept_pii,
        unlocated=tuple({"key": c.key, "type": c.type or "", "value": c.value} for c in ordered),
        possible_leak=any(_is_leak(c, view) for c in ordered),
    )
    return template_row, diagnostics
