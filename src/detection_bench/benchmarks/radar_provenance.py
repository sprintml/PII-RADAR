"""Where the surrogates PII-RADAR did not take from its profile come from.

`radar_conditioning` reads a surrogate as *not from the profile* (`UNRELATED`) when it is neither the conditioning
profile's value for its kind -- as written, normalized or as a near copy -- nor one of the profile's other fields.
This module takes those spans apart in two readings.

**What the surrogate is made of.** Its letters and digits (case and Latin diacritics folded) are tiled by the
longest pieces, at least `MIN_PIECE` characters long, that it shares with the profile's value for its kind (`own`:
the kind's fields and derived forms, as the conditioning reads them), with the profile's other fields (`other`, the
ISO `region` included) and with the original gold value (`original`). `classify` turns the tiling into one class, in
this precedence:

- the profile has no field for the kind, so there was nothing to copy;
- the whole profile value is in the surrogate: repeated (`Vanessa Vanessa Iadanza`), next to part of the original
  (`Sante Breitner` for `Helga Breitner`), next to other fields (`Brøndbyvester, Central Jutland, Denmark` in a city
  slot), or next to anything else, which reads as garbled;
- a date with the profile's year but another day or month, which also reads as garbled (dates have no near copies in
  the conditioning), or with the original's year, which reads as part of the original, edited;
- the profile value and the original mixed, each covering at least `MIX` of the characters;
- the original covering most of them: part of the original, edited (`1. Januar 1955` for `11. Januar 1955`);
- a piece of the profile value (`Anders` for `Andersson`, PII-RADAR's decoder stopping at a token boundary);
- the profile value covering most of the characters with edits past the near-copy distance: garbled;
- a fragment of the original in a script where one character is a syllable (`鈴` of `鈴木健太`): part of the original;
- a piece, code or initials of another field: the state code `CL` in a slot a benchmark labels as a state;
- otherwise not traceable (single letters, broken bytes, heavy garbling).

The two classes of the original keep part of it, not the original value: a surrogate holds the whole original as
written only when PII-RADAR added characters around an untouched value (`35234 7890 1234 5678`), which
`holds_whole_original` finds.

**How PII-RADAR's own edit lined up with the gold span**, read off its `radar_replacements` ledger in the scrubbed file:
the edit was the span, it was wider than the span (the replacement then covers neighbouring text), it lay inside the
span (part of the original was never edited), or no edit overlaps the span. This follows the precedence of
`radar.classify_span`, which took the surrogate from the exact ledger pair, else from the anchor capture, else from a
ledger pair that contains the value.

The pass over the scrubbed files (`load_documents`, cached as parquet) also brings each gold span's `source_label`.
Nemotron-PII's CITY, for one, is a city, a state or a county. It also feeds two checks that the values do not come
from elsewhere: another document's profile, and another gold value of the same document. The classes are heuristic,
a reading aid for the conditioning figure rather than a metric.
"""

from __future__ import annotations

import difflib
import json
import math
import multiprocessing
import os
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeVar

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.figure import Figure

from ..blind_mia.radar_slots import trim_candidate
from ..common.env import DATA_UNIVERSE
from ..common.jsonl import read_jsonl
from ..common.paths import split_scrubbed_stem
from ..common.plot_utils import BASELINE_COLOR, COLORS_LIST, FIGURE_SIZE_TWOCOL_IN
from ..common.text import match_view, strip_diacritics
from . import radar_conditioning as rc
from . import replaced_spans as rs
from . import surrogate_outcomes as so
from .eval import EVAL_VERSION, PARTIAL_SUFFIX, source_stamp
from .gold_anchor import anchor_record_spans
from .gold_label import LABEL_KEY, SOURCE_LABEL_KEY
from .gold_prefix import SPANS_KEY, VALUE_KEY
from .radar import RADAR_REPLACEMENTS_COLUMN, LedgerEntry, parse_ledger
from .registry import EVAL_BENCHMARK_NAMES

# --- Classes ------------------------------------------------------------------------------------------------

PIECE_OF_VALUE: Final = "piece_of_value"
REPEATED: Final = "repeated"
GARBLED: Final = "garbled"
WITH_OTHER_FIELDS: Final = "with_other_fields"
OTHER_FIELD_PIECE: Final = "other_field_piece"
WITH_ORIGINAL: Final = "with_original"
ORIGINAL_EDITED: Final = "original_edited"
NO_SUCH_FIELD: Final = "no_such_field"
UNTRACED: Final = "untraced"
# Table order: the profile value damaged, the profile value beside other text, another field, part of the original,
# nothing.
CLASSES: Final = (
    PIECE_OF_VALUE,
    REPEATED,
    GARBLED,
    WITH_OTHER_FIELDS,
    OTHER_FIELD_PIECE,
    WITH_ORIGINAL,
    ORIGINAL_EDITED,
    NO_SUCH_FIELD,
    UNTRACED,
)
CLASS_NAMES: Mapping[str, str] = MappingProxyType(
    {
        PIECE_OF_VALUE: "Piece of the profile value",
        REPEATED: "Profile value, repeated",
        GARBLED: "Profile value, garbled",
        WITH_OTHER_FIELDS: "Profile value + other fields",
        OTHER_FIELD_PIECE: "Piece or code of another field",
        WITH_ORIGINAL: "Profile value + part of the original",
        ORIGINAL_EDITED: "Part of the original, edited",
        NO_SUCH_FIELD: "Profile has no such field",
        UNTRACED: "Not traceable",
    }
)

# The figure draws families of classes: past six classes the stacked segments stop being told apart.
DAMAGED: Final = "damaged"
ORIGINAL_KEPT: Final = "original_kept"
FAMILY_BY_CLASS: Mapping[str, str] = MappingProxyType(
    {
        PIECE_OF_VALUE: DAMAGED,
        REPEATED: DAMAGED,
        GARBLED: DAMAGED,
        WITH_OTHER_FIELDS: WITH_OTHER_FIELDS,
        OTHER_FIELD_PIECE: OTHER_FIELD_PIECE,
        WITH_ORIGINAL: ORIGINAL_KEPT,
        ORIGINAL_EDITED: ORIGINAL_KEPT,
        NO_SUCH_FIELD: NO_SUCH_FIELD,
        UNTRACED: UNTRACED,
    }
)
# From the baseline up: the profile's own value damaged, then less and less of the profile.
FAMILIES: Final = (DAMAGED, WITH_OTHER_FIELDS, OTHER_FIELD_PIECE, ORIGINAL_KEPT, NO_SUCH_FIELD, UNTRACED)
# Kept short: a legend wider than the axes runs over the y label of the per-benchmark figure.
FAMILY_NAMES: Mapping[str, str] = MappingProxyType(
    {
        DAMAGED: "Profile value, damaged",
        WITH_OTHER_FIELDS: "Value + other fields",
        OTHER_FIELD_PIECE: "Piece of another field",
        ORIGINAL_KEPT: "Part of the original kept",
        NO_SUCH_FIELD: "No such profile field",
        UNTRACED: "Not traceable",
    }
)
# This order passed the dataviz palette validator on the light surface (adjacent CVD Delta E >= 15.8, normal vision
# >= 18.5). Light blue, orange and pink sit below 3:1 against white, so the notebook prints the table beside the
# figure. The residue keeps the conditioning figure's red.
FAMILY_COLORS: Mapping[str, str] = MappingProxyType(
    {
        DAMAGED: COLORS_LIST[8],
        WITH_OTHER_FIELDS: COLORS_LIST[11],
        OTHER_FIELD_PIECE: COLORS_LIST[3],
        ORIGINAL_KEPT: COLORS_LIST[1],
        NO_SUCH_FIELD: COLORS_LIST[7],
        UNTRACED: BASELINE_COLOR,
    }
)

EDIT_IS_SPAN: Final = "edit_is_span"
EDIT_WIDER: Final = "edit_wider"
EDIT_INSIDE: Final = "edit_inside"
NO_EDIT: Final = "no_edit"
EDITS: Final = (EDIT_IS_SPAN, EDIT_WIDER, EDIT_INSIDE, NO_EDIT)
EDIT_NAMES: Mapping[str, str] = MappingProxyType(
    {
        EDIT_IS_SPAN: "Edit is the gold span",
        EDIT_WIDER: "Edit wider than the span",
        EDIT_INSIDE: "Edit inside the span (original partly kept)",
        NO_EDIT: "No edit overlaps the span",
    }
)

# --- Rules --------------------------------------------------------------------------------------------------

# A shared piece of one or two characters (two digits, a syllable) is as likely a coincidence as a copy.
MIN_PIECE: Final = 3
# A source covering this share of the surrogate's characters is where the surrogate mostly comes from.
MOST: Final = 0.5
# The profile value and the original each covering this share make a mix of the two.
MIX: Final = 0.25
# A state, country or region written as a code: `CL` (Castilla - Leon), `BFC`, `RU`.
MIN_CODE_CHARS: Final = 2
MAX_CODE_CHARS: Final = 4
CODE_FIELDS: Final = frozenset({"state", "country", "city", rs.PROFILE_REGION_FIELD})
# The kinds whose slots take such codes: places, and the identifiers a country code prefixes. A two-letter name or
# e-mail fragment matches some code by chance, so those kinds are not read for one.
CODE_KINDS: Final = frozenset(
    {"CITY", "STREET", "ZIPCODE", "COUNTRY", "PASSPORT", "NATIONAL_ID", "TAX_ID", "SSN", "DRIVER_LICENSE"}
)
YEAR_RE: Final = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_ALNUM_RE: Final = re.compile(r"[^\W_]+", re.UNICODE)

SOURCE_OWN: Final = "own"
SOURCE_OTHER: Final = "other"
SOURCE_ORIGINAL: Final = "original"
# The rest of a surrogate that holds the whole profile value, read against that value alone first.
SOURCE_SAME: Final = "same"
# The field an own value stands for when the profile states it in parts (`radar_conditioning.DERIVED_BY_KIND`).
DERIVED_FIELD_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "PERSON_NAME": "full name",
        "USERNAME": "e-mail local part",
        "ADDRESS": "address form",
        "STREET": "street of the address",
    }
)
DERIVED_FIELD: Final = "derived"

Name = TypeVar("Name")

# Fields any two profiles share by chance, left out of the other-document check, and the shortest surrogate it reads.
# Sex and gender are left out of the provenance: a value of a few letters (`F`, `Male`, `Femme`) shares most of its
# characters with any other spelling of either sex, so the tiling reads translations and abbreviations of the original
# (`Femenino`, `Fem`) as kept or garbled values rather than as a reading of where the surrogate came from.
EXCLUDED_KINDS: Final = frozenset({"SEX", "GENDER"})

COARSE_FIELDS: Final = frozenset({rs.PROFILE_REGION_FIELD, "sex", "age", "country", "state", "cvv", "card_expiry"})
MIN_OTHER_DOCUMENT_CHARS: Final = 6

# --- Columns ------------------------------------------------------------------------------------------------

SOURCE_LABEL: Final = "source_label"
EDIT: Final = "edit"
PROVENANCE: Final = "provenance"
FAMILY: Final = "family"
OWN_SHARE: Final = "own_share"
OTHER_SHARE: Final = "other_share"
ORIGINAL_SHARE: Final = "original_share"
WHOLE_ORIGINAL: Final = "whole_original"
WHOLE_ORIGINAL_FOLDED: Final = "whole_original_folded"
SHARE_SUFFIX: Final = "_share"
ALL_CLASSES_NAME: Final = "All classes"
LEDGER: Final = "ledger"
GOLD_SPANS: Final = "gold_spans"
DOCUMENT_COLUMNS: Final = (rs.BENCHMARK, rs.SCRUBBER, rs.RECORD_ID, LEDGER, GOLD_SPANS)
SPANS: Final = rc.SPANS
RED_SPANS: Final = "n_not_from_profile"
RED_SHARE: Final = "not_from_profile"
REST: Final = "rest"
OTHER_DOCUMENT: Final = "other_document_profile"
SAME_DOCUMENT_GOLD: Final = "same_document_gold"
DISTANCE_BIN: Final = "own_distance"
NO_OWN_VALUE: Final = "no own value"
# Normalized Levenshtein distance to the nearest own value; the conditioning's near-copy cut is 0.3.
DISTANCE_EDGES: Final = (-math.inf, 0.0, 0.3, 0.4, 0.5, 0.75, 1.0)
DISTANCE_LABELS: Final = ("0", "(0, 0.3]", "(0.3, 0.4]", "(0.4, 0.5]", "(0.5, 0.75]", "(0.75, 1]")
TOP_SOURCE_LABELS: Final = 20
EXAMPLES_PER_CELL: Final = 3

# --- Cache --------------------------------------------------------------------------------------------------

# Bump when a column or the row rule of the document table changes; every cached table is then rebuilt.
DOCUMENTS_VERSION: Final = 1
DOCUMENTS_DIR: Final = rs.CACHE_DIR / "provenance"
DOCUMENTS_SUFFIX: Final = ".documents.parquet"
HEADER_KEY: Final = b"radar_provenance"

FIGURE_FORMATS: Final = ("pdf", "png")
PNG_DPI: Final = 300
Y_TICK_STEP: Final = 5.0


def normalized(value: object) -> str:
    """Letters and digits only, case and Latin diacritics folded (`Källqvist` reads `kallqvist`); '' for a non-string."""
    if not isinstance(value, str):
        return ""
    return "".join(_ALNUM_RE.findall(strip_diacritics(value))).casefold()


def _uncovered_runs(covered: Sequence[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_covered in enumerate(covered):
        if not is_covered and start is None:
            start = index
        elif is_covered and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(covered)))
    return runs


def tiling(
    text: str, sources: Sequence[tuple[Name, str]], *, min_piece: int = MIN_PIECE
) -> list[tuple[int, int, Name]]:
    """`(start, end, name)` of the pieces a greedy tiling of `text` takes from the sources, in text order: the longest
    piece any source shares with a still uncovered run first, ties to the earlier source. Characters no piece of
    `min_piece` or more covers stay out.

    `sources` are `(name, text)` pairs; several may share a name, and a source may explain several pieces (a value
    written twice).
    """
    matchers = [
        (rank, name, difflib.SequenceMatcher(None, "", source, autojunk=False))
        for rank, (name, source) in enumerate(sources)
        if len(source) >= min_piece
    ]
    covered = [False] * len(text)
    pieces: list[tuple[int, int, Name]] = []
    while True:
        best: tuple[int, int, int, Name] | None = None  # (size, -rank, start, name)
        for start, end in _uncovered_runs(covered):
            if end - start < min_piece:
                continue
            for rank, name, matcher in matchers:
                matcher.set_seq1(text[start:end])
                match = matcher.find_longest_match(0, end - start, 0, len(matcher.b))
                if match.size >= min_piece and (best is None or (match.size, -rank) > best[:2]):
                    best = (match.size, -rank, start + match.a, name)
        if best is None:
            break
        size, _, at, name = best
        covered[at : at + size] = [True] * size
        pieces.append((at, at + size, name))
    return sorted(pieces, key=lambda piece: piece[0])


def attribute(text: str, sources: Sequence[tuple[str, str]], *, min_piece: int = MIN_PIECE) -> Counter[str]:
    """The characters of `text` each source explains, by the pieces of its `tiling`."""
    counts: Counter[str] = Counter()
    for start, end, name in tiling(text, sources, min_piece=min_piece):
        counts[name] += end - start
    return counts


def _initials(value: str) -> str:
    """The first letters of a value's capitalised words: `Centre-Val de Loire` -> `cvl`."""
    words = [word for word in re.split(r"[\s\-'’,./]+", strip_diacritics(value)) if word]
    return "".join(word[0] for word in words if word[0].isupper()).casefold()


def _is_subsequence(code: str, text: str) -> bool:
    letters = iter(text)
    return all(char in letters for char in code)


def is_code(text: str, value: str) -> bool:
    """Whether `text` (normalized) writes `value` as a short code: its initials (`CVL`), its first letters (`LU` for
    Lublin), or letters of it in order from its first (`BFC` for Bourgogne-Franche-Comte, `CB` for Cantabria)."""
    target = normalized(value)
    if not (MIN_CODE_CHARS <= len(text) <= MAX_CODE_CHARS) or not text.isalpha() or not target:
        return False
    return text == _initials(value) or (text[0] == target[0] and _is_subsequence(text, target))


def _years(texts: Sequence[str]) -> set[str]:
    return {year for text in texts for year in YEAR_RE.findall(text)}


@dataclass(frozen=True)
class Reading:
    """One surrogate's class and the shares of its characters the profile value, other fields and the original explain."""

    provenance: str
    own: float
    other: float
    original: float


def _rest_class(text: str, value: str, owns: Sequence[str], others: Sequence[str], original: str) -> str:
    """The class of a surrogate holding the whole profile value `value`, read from what else it holds."""
    at = text.index(value)
    rest = f"{text[:at]} {text[at + len(value) :]}"
    runs = [run for run in rest.split() if run]
    if not runs:
        # The profile's characters in a spelling the kind's canonical form does not read.
        return GARBLED
    if any(value in run for run in runs):
        return REPEATED
    rest_chars = sum(len(run) for run in runs)
    sources = [
        (SOURCE_SAME, value),
        (SOURCE_ORIGINAL, original),
        *[(SOURCE_OTHER, other) for other in others],
        *[(SOURCE_OTHER, own) for own in owns if own != value],
    ]
    counts: Counter[str] = Counter()
    for run in runs:
        counts.update(attribute(run, sources))
        if run in value and len(run) < MIN_PIECE:
            counts[SOURCE_SAME] += len(run)
    if counts[SOURCE_SAME] >= MOST * rest_chars:
        return REPEATED
    if counts[SOURCE_ORIGINAL] >= max(MIN_PIECE, MIX * rest_chars):
        return WITH_ORIGINAL
    if counts[SOURCE_OTHER] >= max(MIN_PIECE, MIX * rest_chars):
        return WITH_OTHER_FIELDS
    return GARBLED


def own_values(kind: str, profiles: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """The kind's profile values normalized, each once in `expected_values` order, with the field each one is (a
    derived form by `DERIVED_FIELD_NAMES`)."""
    fields = rc.SWEEP_FIELDS_BY_KIND[kind]
    values: dict[str, str] = {}
    for value, _ in rc.expected_values(kind, profiles):
        text = normalized(value)
        if text and text not in values:
            values[text] = next(
                (field for profile in profiles for field in fields if normalized(profile.get(field)) == text),
                DERIVED_FIELD_NAMES.get(kind, DERIVED_FIELD),
            )
    return values


def other_values(kind: str, profiles: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """The profiles' other fields normalized, each value once in profile order, with the first field that holds it."""
    own_fields = set(rc.FIELDS_BY_KIND.get(kind, ()))
    values: dict[str, str] = {}
    for profile in profiles:
        for field, value in profile.items():
            if field not in own_fields and (text := normalized(value)) and text not in values:
                values[text] = field
    return values


def read_surrogate(
    surrogate: object, gold: object, kind: str, profiles: Sequence[Mapping[str, str]], *, no_field: bool
) -> Reading:
    """The class of a surrogate that is not from the profile (see the module docstring for the precedence)."""
    text = normalized(surrogate)
    original = normalized(gold)
    owns = list(own_values(kind, profiles))
    own_fields = set(rc.FIELDS_BY_KIND.get(kind, ()))
    others = list(other_values(kind, profiles))
    shares = attribute(
        text,
        [
            *[(SOURCE_OWN, own) for own in owns],
            *[(SOURCE_OTHER, other) for other in others],
            (SOURCE_ORIGINAL, original),
        ],
    )
    length = max(len(text), 1)
    own, other, kept = (shares[source] / length for source in (SOURCE_OWN, SOURCE_OTHER, SOURCE_ORIGINAL))

    def reading(provenance: str) -> Reading:
        return Reading(provenance, own, other, kept)

    if no_field:
        return reading(NO_SUCH_FIELD)
    if not text:
        return reading(UNTRACED)
    whole = sorted((value for value in owns if len(value) >= MIN_PIECE and value in text), key=len, reverse=True)
    if whole:
        return reading(_rest_class(text, whole[0], owns, others, original))
    if kind == "DOB":
        years = set(YEAR_RE.findall(str(surrogate)))
        if years & _years([value for value, _ in rc.expected_values(kind, profiles)]):
            return reading(GARBLED)
        if isinstance(gold, str) and years & _years([gold]):
            return reading(ORIGINAL_EDITED)
    if own >= MIX and kept >= MIX:
        return reading(WITH_ORIGINAL)
    if kept >= MOST:
        return reading(ORIGINAL_EDITED)
    if len(text) >= MIN_CODE_CHARS and any(text in value and text != value for value in owns):
        return reading(PIECE_OF_VALUE)
    if own >= MOST:
        return reading(GARBLED)
    # Shorter than a piece, but in CJK, Hangul or Thai one character is a syllable of the name it was cut from.
    if original and text != original and text in original and not text.isascii():
        return reading(ORIGINAL_EDITED)
    if other >= MOST:
        return reading(OTHER_FIELD_PIECE)
    # Shorter than a piece: a short field the conditioning's sweep does not read (the ISO region, a CVV), whole or in
    # part, or a code of a place -- read only in the slots that take codes.
    if kind in CODE_KINDS and (
        any(text in value for value in others)
        or any(
            is_code(text, value)
            for profile in profiles
            for field, value in profile.items()
            if field in CODE_FIELDS and field not in own_fields
        )
    ):
        return reading(OTHER_FIELD_PIECE)
    return reading(UNTRACED)


def classify(
    surrogate: object, gold: object, kind: str, profiles: Sequence[Mapping[str, str]], *, no_field: bool = False
) -> str:
    """`read_surrogate`'s class alone."""
    return read_surrogate(surrogate, gold, kind, profiles, no_field=no_field).provenance


def holds_whole_original(gold: object, surrogate: object, *, folded: bool = False) -> bool:
    """Whether the surrogate holds the whole original value: as written, letter for letter (`35234 7890 1234 5678`
    for `5234 7890 1234 5678`), or with `folded` in its letters and digits alone, case and Latin diacritics folded
    (`+3358 50 123 4567` for `+358 50 123 4567`). An original of fewer than `MIN_PIECE` letters and digits is left
    out: `CA` inside `CAL` is chance, not a copy."""
    if not isinstance(gold, str) or not isinstance(surrogate, str):
        return False
    original = normalized(gold)
    if len(original) < MIN_PIECE:
        return False
    return original in normalized(surrogate) if folded else gold in surrogate


@dataclass(frozen=True)
class Piece:
    """A run of a surrogate's normalized characters, the source it comes from (`SOURCE_OWN`, `SOURCE_OTHER`,
    `SOURCE_ORIGINAL`; None for a run no source explains) and the profile field it is (None for the original)."""

    text: str
    source: str | None
    field: str | None


def explain(surrogate: object, gold: object, kind: str, profiles: Sequence[Mapping[str, str]]) -> list[Piece]:
    """The surrogate's normalized characters as the runs `read_surrogate`'s tiling cuts them into, in text order."""
    text = normalized(surrogate)
    sources = [
        *[((SOURCE_OWN, field), value) for value, field in own_values(kind, profiles).items()],
        *[((SOURCE_OTHER, field), value) for value, field in other_values(kind, profiles).items()],
        ((SOURCE_ORIGINAL, None), normalized(gold)),
    ]
    pieces: list[Piece] = []
    at = 0
    for start, end, (source, field) in tiling(text, sources):
        if start > at:
            pieces.append(Piece(text[at:start], None, None))
        pieces.append(Piece(text[start:end], source, field))
        at = end
    if at < len(text):
        pieces.append(Piece(text[at:], None, None))
    return pieces


def _ledger_key(text: str) -> str:
    return match_view(str(text)).casefold()


def edit_alignment(gold: str, surrogate: str, entries: Sequence[LedgerEntry]) -> str:
    """How PII-RADAR's edit lined up with the gold span `gold`, given the record's ledger and the eval's surrogate.

    The eval took the surrogate from the ledger pair naming the value, else from the anchor capture, else from a
    pair whose original contains the value. So an exact pair means the edit was the span. A containing pair whose
    replacement is the surrogate means the edit was wider than the span. A pair inside the value means the edit
    covered part of it, and the anchor capture holds the rest of the original.
    """
    value = _ledger_key(gold)
    if not value:
        return NO_EDIT
    keys = [(_ledger_key(original), replacement) for original, replacement, _ in entries]
    if any(key == value for key, _ in keys):
        return EDIT_IS_SPAN
    written = trim_candidate(str(surrogate))
    wider = [replacement for key, replacement in keys if value in key]
    if any(trim_candidate(replacement) == written for replacement in wider):
        return EDIT_WIDER
    if any(key and key in value for key, _ in keys):
        return EDIT_INSIDE
    return EDIT_WIDER if wider else NO_EDIT


# --- Documents ----------------------------------------------------------------------------------------------


def collect_documents(scrubbed_path: Path) -> pd.DataFrame:
    """One row per record of a PII-RADAR scrubbed file: its ledger as stored and its re-anchored gold spans as JSON
    `[label, value, source label]` triples, numbered like `replaced_spans.collect` numbers them."""
    path = Path(scrubbed_path)
    benchmark = path.parent.name
    _, scrubber = split_scrubbed_stem(path)
    rows = []
    for record_id, record in enumerate(read_jsonl(path)):
        ledger = record.get(RADAR_REPLACEMENTS_COLUMN)
        spans = anchor_record_spans(record, benchmark).get(SPANS_KEY) or ()
        rows.append(
            {
                rs.BENCHMARK: benchmark,
                rs.SCRUBBER: scrubber,
                rs.RECORD_ID: record_id,
                LEDGER: ledger if isinstance(ledger, str) or ledger is None else json.dumps(ledger, ensure_ascii=False),
                GOLD_SPANS: json.dumps(
                    [
                        [str(span.get(LABEL_KEY)), str(span.get(VALUE_KEY)), span.get(SOURCE_LABEL_KEY)]
                        for span in spans
                    ],
                    ensure_ascii=False,
                ),
            }
        )
    return pd.DataFrame(rows, columns=list(DOCUMENT_COLUMNS))


def documents_path(scrubbed_path: Path, cache_dir: Path = DOCUMENTS_DIR) -> Path:
    path = Path(scrubbed_path)
    _, scrubber = split_scrubbed_stem(path)
    return Path(cache_dir) / f"{path.parent.name}.{scrubber}{DOCUMENTS_SUFFIX}"


def _header(scrubbed_path: Path) -> dict[str, object]:
    return {
        "documents_version": DOCUMENTS_VERSION,
        "eval_version": EVAL_VERSION,
        "data_universe": DATA_UNIVERSE,
        "source": source_stamp(Path(scrubbed_path)),
    }


def _cached_header(target: Path) -> dict[str, object] | None:
    if not target.exists():
        return None
    raw = (pq.read_schema(target).metadata or {}).get(HEADER_KEY)
    return json.loads(raw) if raw is not None else None


def collect_and_write(scrubbed_path: Path, *, cache_dir: Path = DOCUMENTS_DIR) -> None:
    """`collect_documents` of one file into its cache table (the process-pool job: nothing large travels back)."""
    table = pa.Table.from_pandas(collect_documents(scrubbed_path), preserve_index=False)
    metadata = {**(table.schema.metadata or {}), HEADER_KEY: json.dumps(_header(scrubbed_path)).encode("utf-8")}
    target = documents_path(scrubbed_path, cache_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial_path = target.with_name(target.name + PARTIAL_SUFFIX)
    pq.write_table(table.replace_schema_metadata(metadata), partial_path)
    os.replace(partial_path, target)


def load_documents(
    scrubbed_paths: Sequence[Path], *, workers: int, cache_dir: Path = DOCUMENTS_DIR, force: bool = False
) -> pd.DataFrame:
    """The document tables of every file, concatenated; stale or missing ones are built first on a process pool."""
    paths = [Path(path) for path in scrubbed_paths]
    stale = [path for path in paths if force or _cached_header(documents_path(path, cache_dir)) != _header(path)]
    if stale:
        # Forkserver, as in `radar_conditioning`: the notebook kernel is multithreaded by the time this runs.
        with ProcessPoolExecutor(
            max_workers=max(1, min(workers, len(stale))), mp_context=multiprocessing.get_context("forkserver")
        ) as pool:
            list(pool.map(partial(collect_and_write, cache_dir=cache_dir), stale))
    frames = [pd.read_parquet(documents_path(path, cache_dir)) for path in paths]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(DOCUMENT_COLUMNS))


@dataclass(frozen=True)
class Document:
    """One record's ledger entries and gold spans, as `provenance_frame` reads them."""

    entries: tuple[LedgerEntry, ...]
    source_by_span: Mapping[tuple[str, str], str]
    source_by_value: Mapping[str, str]
    gold_values: frozenset[str]


def _document(ledger: object, gold_spans: object) -> Document:
    spans = json.loads(gold_spans) if isinstance(gold_spans, str) else []
    source_by_span: dict[tuple[str, str], str] = {}
    source_by_value: dict[str, str] = {}
    for label, value, source in spans:
        if source:
            source_by_span.setdefault((label, value), source)
            source_by_value.setdefault(value, source)
    return Document(
        entries=tuple(parse_ledger(ledger)),
        source_by_span=source_by_span,
        source_by_value=source_by_value,
        gold_values=frozenset(normalized(value) for _, value, _ in spans),
    )


# --- Frames -------------------------------------------------------------------------------------------------


def provenance_frame(frame: pd.DataFrame, profiles: pd.DataFrame, documents: pd.DataFrame) -> pd.DataFrame:
    """`frame` (a `radar_conditioning` frame) with every span's source label and edit alignment, and, on its rows not
    from the profile, the class, its family and the shares of the surrogate the three sources explain."""
    lookup = rc.parsed_profiles(profiles)
    raw = dict(
        zip(rc.document_keys(documents), zip(documents[LEDGER], documents[GOLD_SPANS], strict=True), strict=True)
    )

    @lru_cache(maxsize=4096)
    def document(key: rc.DocumentKey) -> Document | None:
        return _document(*raw[key]) if key in raw else None

    labels, edits, readings = [], [], []
    for key, label, gold, surrogate, own, no_field in zip(
        rc.document_keys(frame),
        frame[rs.LABEL],
        frame[rs.GOLD],
        frame[rs.SURROGATE],
        frame[rc.OWN],
        frame[rc.NO_FIELD],
        strict=True,
    ):
        found = document(key)
        gold, surrogate = str(gold), str(surrogate)
        if found is None:
            labels.append(None)
            edits.append(None)
        else:
            labels.append(found.source_by_span.get((label, gold)) or found.source_by_value.get(gold))
            edits.append(edit_alignment(gold, surrogate, found.entries))
        readings.append(
            read_surrogate(surrogate, gold, label, lookup.get(key, []), no_field=bool(no_field))
            if own == rc.UNRELATED
            else None
        )
    provenance = [reading.provenance if reading is not None else None for reading in readings]
    return frame.assign(
        **{
            SOURCE_LABEL: pd.array(labels, dtype="string"),
            EDIT: pd.array(edits, dtype="string"),
            PROVENANCE: pd.array(provenance, dtype="string"),
            FAMILY: pd.array([FAMILY_BY_CLASS.get(value) if value else None for value in provenance], dtype="string"),
            OWN_SHARE: [reading.own if reading is not None else np.nan for reading in readings],
            OTHER_SHARE: [reading.other if reading is not None else np.nan for reading in readings],
            ORIGINAL_SHARE: [reading.original if reading is not None else np.nan for reading in readings],
        }
    )


def _not_from_profile(frame: pd.DataFrame) -> pd.Series:
    return frame[rc.OWN] == rc.UNRELATED


def class_table(
    frame: pd.DataFrame,
    *,
    by: str,
    order: Sequence[str],
    pooled: str,
    column: str = PROVENANCE,
    classes: Sequence[str] = CLASSES,
) -> pd.DataFrame:
    """Per `by` key (and the pooled key last): the share of its spans not from the profile in each class (a row sums
    to one), those spans (`RED_SPANS`), their share of every replaced span (`RED_SHARE`) and every replaced span."""
    red = frame.loc[_not_from_profile(frame), [by, column]]
    counts = (
        pd.concat([red, red.assign(**{by: pooled})])
        .groupby([by, column])
        .size()
        .unstack(column, fill_value=0)
        .reindex(columns=list(classes), fill_value=0)
    )
    every = pd.concat([frame[[by]], frame[[by]].assign(**{by: pooled})]).groupby(by).size()
    index = [*[key for key in order if key in every.index], pooled]
    counts = counts.reindex(index=index, fill_value=0)
    n_red = counts.sum(axis=1)
    table = counts.div(n_red.where(n_red > 0), axis=0)
    table[RED_SPANS] = n_red
    table[RED_SHARE] = n_red / every.reindex(index)
    table[SPANS] = every.reindex(index)
    table.columns.name = None
    table.index.name = by
    return table


def family_shares(table: pd.DataFrame) -> pd.DataFrame:
    """A family `class_table` as shares of every replaced span: a row sums to its share not from the profile."""
    return table[list(FAMILIES)].mul(table[RED_SHARE], axis=0)


def edit_table(frame: pd.DataFrame) -> pd.DataFrame:
    """How PII-RADAR's edit lined up with the gold span, for the spans not from the profile and for every other replaced
    span: each group's shares and its spans."""
    data = frame.dropna(subset=[EDIT])
    group = np.where(_not_from_profile(data), RED_SHARE, REST)
    counts = pd.crosstab(data[EDIT], group).reindex(index=list(EDITS), columns=[RED_SHARE, REST], fill_value=0)
    table = counts.div(counts.sum(axis=0), axis=1)
    table[f"{RED_SHARE}_{SPANS}"] = counts[RED_SHARE]
    table[f"{REST}_{SPANS}"] = counts[REST]
    table.index = pd.Index([EDIT_NAMES[edit] for edit in table.index], name=EDIT)
    table.columns.name = None
    return table


def whole_original(frame: pd.DataFrame, *, folded: bool = False) -> pd.Series:
    """Per span, whether its surrogate holds the whole original value (`holds_whole_original`)."""
    return pd.Series(
        [
            holds_whole_original(gold, surrogate, folded=folded)
            for gold, surrogate in zip(frame[rs.GOLD], frame[rs.SURROGATE])
        ],
        index=frame.index,
        dtype=bool,
    )


def whole_original_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per class, then pooled: the spans not from the profile and those whose surrogate holds the whole original
    value, as written (`WHOLE_ORIGINAL`) and in its letters and digits alone (`WHOLE_ORIGINAL_FOLDED`), each with
    its share of the class."""
    red = frame[_not_from_profile(frame)]
    counts = pd.DataFrame(
        {
            SPANS: red.groupby(PROVENANCE).size(),
            **{
                column: whole_original(red, folded=folded).groupby(red[PROVENANCE]).sum()
                for column, folded in ((WHOLE_ORIGINAL, False), (WHOLE_ORIGINAL_FOLDED, True))
            },
        }
    ).reindex(list(CLASSES), fill_value=0)
    counts.loc[ALL_CLASSES_NAME] = counts.sum()
    table = pd.DataFrame({SPANS: counts[SPANS]}, index=counts.index)
    for column in (WHOLE_ORIGINAL, WHOLE_ORIGINAL_FOLDED):
        table[column] = counts[column]
        table[f"{column}{SHARE_SUFFIX}"] = counts[column] / counts[SPANS].where(counts[SPANS] > 0)
    table.index = pd.Index([CLASS_NAMES.get(key, key) for key in table.index], name=PROVENANCE)
    return table


def source_label_table(frame: pd.DataFrame, *, top: int = TOP_SOURCE_LABELS) -> pd.DataFrame:
    """The (benchmark, kind, source label) cells with the most spans not from the profile: those spans, every
    replaced span of the cell and the share."""
    data = frame.assign(_red=_not_from_profile(frame), **{SOURCE_LABEL: frame[SOURCE_LABEL].fillna("?")})
    table = data.groupby([rs.BENCHMARK, rs.LABEL, SOURCE_LABEL]).agg(
        **{RED_SPANS: ("_red", "sum"), SPANS: ("_red", "size")}
    )
    table[RED_SHARE] = table[RED_SPANS] / table[SPANS]
    return table.sort_values(RED_SPANS, ascending=False).head(top)


def distance_table(frame: pd.DataFrame, *, kinds: Sequence[str]) -> pd.DataFrame:
    """The spans not from the profile by their distance to the nearest own value (the conditioning's near-copy cut is
    0.3): per kind and pooled, the share of the kind's such spans in each bin."""
    red = frame[_not_from_profile(frame)]
    bins = pd.cut(red[rc.OWN_DISTANCE], bins=list(DISTANCE_EDGES), labels=list(DISTANCE_LABELS))
    bins = bins.cat.add_categories([NO_OWN_VALUE]).fillna(NO_OWN_VALUE)
    data = pd.DataFrame({DISTANCE_BIN: bins.reset_index(drop=True), rs.LABEL: red[rs.LABEL].to_numpy()})
    # `crosstab` aligns its two columns on the index, which the pooled copy must not repeat.
    data = pd.concat([data, data.assign(**{rs.LABEL: rc.ALL_KINDS})], ignore_index=True)
    table = pd.crosstab(data[DISTANCE_BIN], data[rs.LABEL], normalize="columns")
    columns = [*[kind for kind in kinds if kind in table.columns], rc.ALL_KINDS]
    return table.reindex(index=[*DISTANCE_LABELS, NO_OWN_VALUE], columns=columns, fill_value=0.0)


def cross_checks(
    frame: pd.DataFrame, profiles: pd.DataFrame, documents: pd.DataFrame, *, kinds: Sequence[str]
) -> pd.DataFrame:
    """Per kind and pooled, the spans not from the profile whose surrogate is a field value of another document's
    profile, or another gold value of its own document, and every span not from the profile.

    The other-document check reads surrogates of `MIN_OTHER_DOCUMENT_CHARS` or more and leaves out `COARSE_FIELDS`.
    Dates, names and cities still match some other profile by chance, from pools that large.
    """
    owner_by_value: dict[str, rc.DocumentKey | None] = {}
    for key, document_profiles in rc.parsed_profiles(profiles).items():
        for profile in document_profiles:
            for field, value in profile.items():
                if field in COARSE_FIELDS or not (text := normalized(value)):
                    continue
                # None marks a value that two documents hold, which is another document's for every reader.
                owner_by_value[text] = key if owner_by_value.get(text, key) == key else None
    gold_values = {
        key: _document(None, spans).gold_values
        for key, spans in zip(rc.document_keys(documents), documents[GOLD_SPANS], strict=True)
    }
    red = frame[_not_from_profile(frame)]
    other_document, same_document = [], []
    for key, gold, surrogate in zip(rc.document_keys(red), red[rs.GOLD], red[rs.SURROGATE], strict=True):
        text = normalized(str(surrogate))
        owner = owner_by_value.get(text, key) if len(text) >= MIN_OTHER_DOCUMENT_CHARS else key
        other_document.append(owner != key)
        same_document.append(
            len(text) >= MIN_PIECE and text in gold_values.get(key, frozenset()) - {normalized(str(gold))}
        )
    data = pd.DataFrame(
        {rs.LABEL: red[rs.LABEL].to_numpy(), OTHER_DOCUMENT: other_document, SAME_DOCUMENT_GOLD: same_document}
    )
    data = pd.concat([data, data.assign(**{rs.LABEL: rc.ALL_KINDS})])
    table = data.groupby(rs.LABEL).agg(
        **{
            OTHER_DOCUMENT: (OTHER_DOCUMENT, "sum"),
            SAME_DOCUMENT_GOLD: (SAME_DOCUMENT_GOLD, "sum"),
            RED_SPANS: (OTHER_DOCUMENT, "size"),
        }
    )
    return table.reindex([*[kind for kind in kinds if kind in table.index], rc.ALL_KINDS])


def examples(frame: pd.DataFrame, *, per_cell: int = EXAMPLES_PER_CELL, seed: int = rc.SEED) -> pd.DataFrame:
    """A few spans not from the profile per (kind, class): the gold value, the surrogate, the profile's value."""
    columns = [rs.BENCHMARK, rs.LABEL, PROVENANCE, SOURCE_LABEL, EDIT, rs.GOLD, rs.SURROGATE, rc.EXPECTED]
    red = frame[_not_from_profile(frame)]
    sample = red.sample(frac=1.0, random_state=seed).groupby([rs.LABEL, PROVENANCE], sort=False).head(per_cell)
    kind_rank = {kind: index for index, kind in enumerate(rc.FIELDS_BY_KIND)}
    class_rank = {name: index for index, name in enumerate(CLASSES)}
    sample = sample.assign(_kind=sample[rs.LABEL].map(kind_rank), _class=sample[PROVENANCE].map(class_rank))
    sample = sample.sort_values(["_kind", "_class"])[columns].reset_index(drop=True)
    return sample.assign(**{PROVENANCE: sample[PROVENANCE].map(CLASS_NAMES)})


def cells(table: pd.DataFrame, *, name: Callable[[str], str], names: Mapping[str, str] = CLASS_NAMES) -> pd.DataFrame:
    """String cells of a `class_table`: the class shares and the share not from the profile in %, the counts."""
    shown = pd.DataFrame(index=table.index)
    for key, label in names.items():
        if key in table:
            shown[label] = table[key].map(lambda share: "" if pd.isna(share) else f"{100.0 * share:.1f}")
    shown["Not from the profile (% of replaced)"] = table[RED_SHARE].map(lambda share: f"{100.0 * share:.1f}")
    shown["Spans not from the profile"] = table[RED_SPANS].map(lambda n: f"{int(n):,d}")
    shown.index = pd.Index([name(key) for key in table.index], name=table.index.name)
    return shown


# --- Figures ------------------------------------------------------------------------------------------------


def plot_family_bars(shares: pd.DataFrame, *, name: Callable[[str], str], pooled: str) -> Figure:
    """One stacked column per kind (or benchmark): its spans not from the profile split into the families, in % of
    every replaced span, so each column is as tall as the red segment of the conditioning figure."""
    figure, ax = plt.subplots(figsize=(FIGURE_SIZE_TWOCOL_IN[0], rc.PANEL_HEIGHT_IN))
    positions = list(range(len(shares)))
    bottom = pd.Series(0.0, index=shares.index)
    for family in FAMILIES:
        share = so.PERCENT * shares[family].fillna(0.0)
        ax.bar(
            positions,
            share,
            width=rc.BAR_WIDTH,
            bottom=bottom,
            color=FAMILY_COLORS[family],
            label=FAMILY_NAMES[family],
            **so.BAR_EDGE,
        )
        bottom = bottom + share
    if pooled in shares.index:
        ax.axvline(list(shares.index).index(pooled) - 0.5, **so.GOLD_RULE_STYLE)
    top = Y_TICK_STEP * math.ceil(max(float(bottom.max()), Y_TICK_STEP) / Y_TICK_STEP)
    ax.set_ylim(0, top)
    ax.set_yticks([Y_TICK_STEP * tick for tick in range(int(top / Y_TICK_STEP) + 1)])
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.yaxis.grid(True, linewidth=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_xticks(positions)
    ax.set_xticklabels([name(key) for key in shares.index], rotation=so.TICK_ROTATION, ha="right")
    ax.set_xlim(-0.6, len(shares) - 0.4)
    ax.set_ylabel("Replaced spans (%)")
    handles, labels = ax.get_legend_handles_labels()
    # Two columns, as the conditioning figures: three run past the axes and over the y label.
    figure.legend(handles, labels, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    figure.set_layout_engine("tight")
    return figure


# --- Build and write ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    """The spans with their provenance columns and, per kind and per benchmark, the class tables and family figures,
    plus the edit alignment, the source labels, the distances, the cross checks and examples."""

    frame: pd.DataFrame
    by_kind: pd.DataFrame
    by_benchmark: pd.DataFrame
    kind_families: pd.DataFrame
    benchmark_families: pd.DataFrame
    edits: pd.DataFrame
    source_labels: pd.DataFrame
    distances: pd.DataFrame
    cross_checks: pd.DataFrame
    examples: pd.DataFrame
    figure: Figure
    benchmark_figure: Figure


def build(
    conditioning: rc.Conditioning,
    profiles: pd.DataFrame,
    documents: pd.DataFrame,
    *,
    benchmarks: Sequence[str] = EVAL_BENCHMARK_NAMES,
    excluded_kinds: frozenset[str] = EXCLUDED_KINDS,
) -> Provenance:
    """The provenance of one rewriter's spans not from the profile, read off its conditioning check.

    `profiles` and `documents` are that rewriter's (`replaced_spans` profiles, `load_documents`); the kinds are the
    conditioning's own, in its order, less `excluded_kinds`, whose spans leave every table and the pooled rows.
    """
    kinds = [kind for kind in conditioning.own.index if kind not in {rc.ALL_KINDS, *excluded_kinds}]
    scrubbers = set(conditioning.frame[rs.SCRUBBER])
    profiles = profiles[profiles[rs.SCRUBBER].isin(scrubbers)]
    documents = documents[documents[rs.SCRUBBER].isin(scrubbers)]
    kept = conditioning.frame[~conditioning.frame[rs.LABEL].isin(excluded_kinds)]
    frame = provenance_frame(kept, profiles, documents)
    by_kind = class_table(frame, by=rs.LABEL, order=kinds, pooled=rc.ALL_KINDS)
    by_benchmark = class_table(frame, by=rs.BENCHMARK, order=benchmarks, pooled=rc.ALL_BENCHMARKS)
    kind_families = family_shares(
        class_table(
            frame.assign(**{PROVENANCE: frame[FAMILY]}), by=rs.LABEL, order=kinds, pooled=rc.ALL_KINDS, classes=FAMILIES
        )
    )
    benchmark_families = family_shares(
        class_table(
            frame.assign(**{PROVENANCE: frame[FAMILY]}),
            by=rs.BENCHMARK,
            order=benchmarks,
            pooled=rc.ALL_BENCHMARKS,
            classes=FAMILIES,
        )
    )
    # Each kind's column of the family figure stands for its red segment in the conditioning figure, so the two must
    # agree. The pooled column cannot be compared once kinds are left out.
    expected = conditioning.own[rc.UNRELATED].reindex(kinds)
    if not np.allclose(kind_families.loc[kinds].sum(axis=1), expected, atol=1e-9):
        raise AssertionError("The provenance shares do not add up to the conditioning's share not from the profile")
    return Provenance(
        frame=frame,
        by_kind=by_kind,
        by_benchmark=by_benchmark,
        kind_families=kind_families,
        benchmark_families=benchmark_families,
        edits=edit_table(frame),
        source_labels=source_label_table(frame),
        distances=distance_table(frame, kinds=kinds),
        cross_checks=cross_checks(frame, profiles, documents, kinds=kinds),
        examples=examples(frame),
        figure=plot_family_bars(kind_families, name=rc.kind_name, pooled=rc.ALL_KINDS),
        benchmark_figure=plot_family_bars(benchmark_families, name=rc.benchmark_name, pooled=rc.ALL_BENCHMARKS),
    )


def write(provenance: Provenance, out_dir: Path, *, stem: str) -> list[Path]:
    """CSVs and the figures under `out_dir`; the paths written. The span CSV holds the spans not from the profile."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    spans = provenance.frame[_not_from_profile(provenance.frame)]
    for suffix, frame in (
        ("spans", spans),
        ("by_kind", provenance.by_kind),
        ("by_benchmark", provenance.by_benchmark),
        ("edits", provenance.edits),
        ("source_labels", provenance.source_labels),
        ("distances", provenance.distances),
        ("cross_checks", provenance.cross_checks),
        ("examples", provenance.examples),
    ):
        path = out_dir / f"{stem}_{suffix}.csv"
        frame.to_csv(path)
        paths.append(path)
    for suffix, figure in (("bars", provenance.figure), ("benchmark_bars", provenance.benchmark_figure)):
        for fmt in FIGURE_FORMATS:
            path = out_dir / f"{stem}_{suffix}.{fmt}"
            figure.savefig(path, bbox_inches="tight", dpi=PNG_DPI if fmt == "png" else None)
            paths.append(path)
    return paths
