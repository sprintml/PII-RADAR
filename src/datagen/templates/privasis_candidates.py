"""The Privasis attribute values a record's text is searched for: one `Candidate` per distinct value string, its key
classified (`privasis_keys.classify_key`), lists and ranges of dates and phones split into items, and full names
adding their given name and surname."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from ..openpii_corpus.privasis import ParsedRow
from .privasis_keys import ORGANIZATION_STEMS, THING_STEMS, KeyClass, classify_key
from .spellings import YEAR_LENGTH, fold
from .types import DATE_TYPE_SET, FULL_NAME, GIVEN_NAME, NAME_TYPE_SET, PHONE, SURNAME

SECTION_ATTRIBUTES_PROFILE = "attributes.profile"
SECTION_ATTRIBUTES_EVENT = "attributes.event"
SECTION_PROFILE = "profile"
ATTRIBUTE_SECTIONS = frozenset({SECTION_ATTRIBUTES_PROFILE, SECTION_ATTRIBUTES_EVENT})
SUBJECT_PERSONA = 1
OTHER_PERSONA = 0
ID_TYPE_KEY = "id_type"
MAX_SCALAR_DEPTH = 3
MIN_VALUE_LENGTH = 2
NULL_VALUES = frozenset(
    ("none", "n/a", "na", "null", "unknown", "not provided", "not applicable", "not specified", "not available",
     "tbd", "tba", "-", "--", "—")
)
FUNCTION_WORD_NAMES = frozenset("He No Me We So An In On Or Do Be By At As If Up Us It Is To Of Am Go My".split())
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
_NAME_HEAD_SPLIT_RE = re.compile(r"[,;(\[]|\s[–—-]\s")
# "2023" alone is a year, not a date; a month name with a year still counts.
MIN_DATE_DIGITS = 5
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
    if key_class.type in DATE_TYPE_SET:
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
    if key_class.type in DATE_TYPE_SET:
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
