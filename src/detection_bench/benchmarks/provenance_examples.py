"""PII-RADAR's surrogates that are not from its profile, shown in the documents they were written into.

`radar_provenance` sorts every span the conditioning check reads as not from the profile into a class. This module
shows such spans as cards:

- the original text around the gold span beside PII-RADAR's output around what replaced it;
- the ledger pairs that touch the span;
- the field each piece of the surrogate comes from (`radar_provenance.explain`);
- the profile the document was rewritten from.

A whole document can be shown the same way, every gold span coloured by the conditioning's reading.

It reads what `benchmark_shape_eval.ipynb` already wrote -- the span tables `radar_provenance.write` and
`radar_conditioning.write` leave under `outputs/detection_bench/radar_conditioning/` -- and PII-RADAR's scrubbed
files, one record at a time through a byte-offset index, so no eval pass runs. The output side is located the way the eval located it: the
anchor capture around the gold span (`radar.capture_span`), else the place the ledger's replacement was written.
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np
import pandas as pd

from ..blind_mia.generated_profiles import is_runaway_capture
from ..blind_mia.radar_slots import trim_candidate
from ..common.paths import SCRUBBED_DIR
from ..common.plot_utils import COLORS_LIST
from ..common.text import match_view
from ..random_split.leak_metrics import GoldSpan, gold_spans_of
from . import radar_conditioning as rc
from . import radar_provenance as rp
from . import replaced_spans as rs
from .gold_anchor import anchor_record_spans
from .gold_label import SOURCE_LABEL_KEY
from .gold_prefix import SPANS_KEY
from .original_copies import VERBATIM_SHARE
from .radar import RADAR_REPLACEMENTS_COLUMN, LedgerEntry, capture_span, neighbour_bounds, parse_ledger, span_slot

SCRUBBED_SPLIT: Final = "documents"
TEXT_KEY: Final = "text"
SCRUBBED_KEY: Final = "scrubbed_text"
DocumentId = tuple[str, int]

# Characters of context on each side of a span on a card, and the longest document shown whole.
CONTEXT_CHARS: Final = 160
MAX_DOCUMENT_CHARS: Final = 2000
EXAMPLES_PER_SECTION: Final = 5
# Examples are spread over these cells, the largest first, so a class is not shown through names alone.
CELL: Final = (rs.BENCHMARK, rs.LABEL)
TOP_CELLS: Final = 4
DOCUMENTS_PER_BENCHMARK: Final = 10
MIN_DOCUMENT_CLASSES: Final = 3

# The span tables come back from CSV as text, so a value such as `NA` or `None` stays the string it was.
FLOAT_COLUMNS: Final = (rc.OWN_DISTANCE, rc.OTHER_DISTANCE, rp.OWN_SHARE, rp.OTHER_SHARE, rp.ORIGINAL_SHARE)
INT_COLUMNS: Final = (rs.RECORD_ID,)
BOOL_COLUMNS: Final = (rc.NO_FIELD,)
TRUE_TEXT: Final = "True"
MATCH_COLUMNS: Final = (rs.BENCHMARK, rs.RECORD_ID, rs.LABEL, rs.GOLD, rs.SURROGATE, rc.OWN)

# Marks are see-through, so the text keeps the page's own colour in a light and in a dark theme.
MARK_ALPHA: Final = 0.35
GOLD_MARK_COLOR: Final = COLORS_LIST[4]
UNREAD_COLOR: Final = "#9A9A9A"
SOURCE_COLORS: Mapping[str | None, str] = MappingProxyType(
    {
        rp.SOURCE_OWN: rp.FAMILY_COLORS[rp.DAMAGED],
        rp.SOURCE_OTHER: rp.FAMILY_COLORS[rp.OTHER_FIELD_PIECE],
        rp.SOURCE_ORIGINAL: rp.FAMILY_COLORS[rp.ORIGINAL_KEPT],
        None: UNREAD_COLOR,
    }
)
SOURCE_NAMES: Mapping[str | None, str] = MappingProxyType(
    {
        rp.SOURCE_OWN: "profile value",
        rp.SOURCE_OTHER: "other field",
        rp.SOURCE_ORIGINAL: "original",
        None: "no source",
    }
)
# A whole-document view colours the conditioning's categories with near copies folded in, as its figure does.
DOCUMENT_CATEGORY_NAMES: Mapping[str, str] = MappingProxyType(
    {
        rc.EXACT: "Profile value, as written",
        rc.REFORMATTED: "Profile value, reformatted or near copy",
        rc.OTHER_FIELD: "Another profile field",
        rc.UNRELATED: "Not from the profile",
    }
)
EMPTY_MARK: Final = "∅"
ELLIPSIS: Final = "…"
_SPACE_RE: Final = re.compile(r"\s")

FONT: Final = "system-ui,-apple-system,'Segoe UI',sans-serif"
MONO: Final = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
CARD_STYLE: Final = (
    "border:1px solid rgba(128,128,128,0.35);border-left:6px solid {color};border-radius:6px;padding:8px 12px;"
    f"margin:10px 0;font-family:{FONT};font-size:13px;line-height:1.5"
)
GRID_STYLE: Final = "display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px;margin:6px 0"
PANEL_STYLE: Final = (
    f"white-space:pre-wrap;overflow-wrap:anywhere;font-family:{MONO};font-size:12px;padding:6px 8px;"
    "border-radius:4px;background:rgba(128,128,128,0.08)"
)
CAPTION_STYLE: Final = "font-size:11px;text-transform:uppercase;letter-spacing:0.04em;opacity:0.7;margin-bottom:2px"
CODE_STYLE: Final = f"font-family:{MONO};background:rgba(128,128,128,0.16);padding:0 3px;border-radius:3px"
MUTED_STYLE: Final = "opacity:0.7"


# --- Reading ------------------------------------------------------------------------------------------------


def scrubbed_path(benchmark: str, scrubber: str, *, scrubbed_dir: Path = SCRUBBED_DIR) -> Path:
    """The rewriter's scrubbed file of one benchmark."""
    return Path(scrubbed_dir) / benchmark / f"{SCRUBBED_SPLIT}.{scrubber}.jsonl"


def read_span_table(path: Path, *, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """A span table a notebook wrote (`radar_provenance` `*_spans.csv`, `radar_conditioning` `*_span_matches.csv`),
    its text cells as written and its numeric and flag columns typed; `columns` reads only those."""
    if columns is None:
        frame = pd.read_csv(path, index_col=0, dtype=str, keep_default_na=False)
    else:
        frame = pd.read_csv(path, usecols=list(columns), dtype=str, keep_default_na=False)
    frame = frame.reset_index(drop=True)
    for column in FLOAT_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in INT_COLUMNS:
        if column in frame:
            frame[column] = frame[column].astype(int)
    for column in BOOL_COLUMNS:
        if column in frame:
            frame[column] = frame[column] == TRUE_TEXT
    return frame


@lru_cache(maxsize=32)
def _line_offsets(path: Path, size: int, mtime_ns: int) -> np.ndarray:
    """Byte offsets of a JSONL file's records, numbered as `read_jsonl` yields them (blank lines skipped). The size
    and the modification time key the cache, so a rewritten file is indexed again."""
    offsets = []
    at = 0
    with Path(path).open("rb") as handle:
        for line in handle:
            if line.strip():
                offsets.append(at)
            at += len(line)
    return np.asarray(offsets, dtype=np.int64)


def read_records(
    documents: Iterable[DocumentId], *, scrubber: str, scrubbed_dir: Path = SCRUBBED_DIR
) -> dict[DocumentId, dict]:
    """The scrubbed records of `documents`, `(benchmark, record_id)` pairs numbered as `replaced_spans.collect`
    numbers them. A file is indexed once per session; afterwards a record costs one seek."""
    ids_by_benchmark: dict[str, set[int]] = defaultdict(set)
    for benchmark, record_id in documents:
        ids_by_benchmark[str(benchmark)].add(int(record_id))
    records: dict[DocumentId, dict] = {}
    for benchmark, ids in ids_by_benchmark.items():
        path = scrubbed_path(benchmark, scrubber, scrubbed_dir=scrubbed_dir)
        stat = path.stat()
        offsets = _line_offsets(path, stat.st_size, stat.st_mtime_ns)
        with path.open("rb") as handle:
            for record_id in sorted(ids):
                handle.seek(int(offsets[record_id]))
                records[(benchmark, record_id)] = json.loads(handle.readline())
    return records


def keys(rows: pd.DataFrame) -> set[DocumentId]:
    """The `(benchmark, record_id)` of the documents `rows` come from."""
    return {(str(benchmark), int(record_id)) for benchmark, record_id in zip(rows[rs.BENCHMARK], rows[rs.RECORD_ID])}


# --- Choosing -----------------------------------------------------------------------------------------------


def pick(
    rows: pd.DataFrame, *, n: int = EXAMPLES_PER_SECTION, seed: int = rc.SEED, by: Sequence[str] = CELL
) -> pd.DataFrame:
    """`n` rows spread over the `by` cells: one random row from each cell in turn, the largest cells first."""
    if rows.empty:
        return rows
    shuffled = rows.sample(frac=1.0, random_state=seed)
    groups = shuffled.groupby(list(by), sort=False)
    ranked = shuffled.assign(_turn=groups.cumcount().to_numpy(), _size=groups[by[0]].transform("size").to_numpy())
    ranked = ranked.sort_values(["_turn", "_size"], ascending=[True, False], kind="stable")
    return ranked.head(n).drop(columns=["_turn", "_size"])


def busy_documents(
    red: pd.DataFrame,
    *,
    benchmarks: Sequence[str],
    per_benchmark: int = DOCUMENTS_PER_BENCHMARK,
    min_classes: int = MIN_DOCUMENT_CLASSES,
) -> pd.DataFrame:
    """Per benchmark, the documents whose spans not from the profile fall into the most classes (at least
    `min_classes`, else the most there are), most first: the candidates for a whole-document view."""
    per_document = (
        red.groupby([rs.BENCHMARK, rs.RECORD_ID])
        .agg(classes=(rp.PROVENANCE, "nunique"), spans=(rp.PROVENANCE, "size"))
        .reset_index()
    )
    per_document = per_document[per_document[rs.BENCHMARK].isin(benchmarks)]
    best = per_document.groupby(rs.BENCHMARK)["classes"].transform("max")
    per_document = per_document[per_document["classes"] >= np.minimum(best, min_classes)]
    rank = {benchmark: index for index, benchmark in enumerate(benchmarks)}
    per_document = per_document.assign(_rank=per_document[rs.BENCHMARK].map(rank)).sort_values(
        ["_rank", "classes", "spans"], ascending=[True, False, False], kind="stable"
    )
    return per_document.groupby(rs.BENCHMARK, sort=False).head(per_benchmark).drop(columns="_rank")


def short_documents(
    candidates: pd.DataFrame,
    records: Mapping[DocumentId, Mapping[str, object]],
    *,
    max_chars: int = MAX_DOCUMENT_CHARS,
    per_benchmark: int = 1,
) -> list[DocumentId]:
    """The first `per_benchmark` candidates of each benchmark whose original fits `max_chars`, in candidate order."""
    chosen: list[DocumentId] = []
    taken: Counter[str] = Counter()
    for key in zip(candidates[rs.BENCHMARK], candidates[rs.RECORD_ID]):
        benchmark, record_id = str(key[0]), int(key[1])
        record = records.get((benchmark, record_id))
        if record is None or taken[benchmark] >= per_benchmark or len(str(record[TEXT_KEY])) > max_chars:
            continue
        chosen.append((benchmark, record_id))
        taken[benchmark] += 1
    return chosen


def document_rows(matches: pd.DataFrame, red: pd.DataFrame, document: DocumentId) -> pd.DataFrame:
    """The conditioning rows of one document, the class of every row not from the profile beside them."""
    benchmark, record_id = document
    on = [rs.LABEL, rs.GOLD, rs.SURROGATE]
    rows = matches[(matches[rs.BENCHMARK] == benchmark) & (matches[rs.RECORD_ID] == record_id)]
    classes = red.loc[(red[rs.BENCHMARK] == benchmark) & (red[rs.RECORD_ID] == record_id), [*on, rp.PROVENANCE]]
    return rows.merge(classes.drop_duplicates(on), on=on, how="left")


# --- Locating -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Located:
    """A gold span in the original (`start`, `end`), what replaced it in the output (None when neither the anchor
    capture nor the ledger's replacement locates it) and the ledger pairs whose original overlaps the gold value."""

    start: int
    end: int
    output: tuple[int, int] | None
    entries: tuple[LedgerEntry, ...]


def _ledger_key(text: str) -> str:
    return match_view(str(text)).casefold()


def overlapping_entries(gold: str, entries: Sequence[LedgerEntry]) -> tuple[LedgerEntry, ...]:
    """The ledger pairs whose original holds the gold value or lies inside it."""
    value = _ledger_key(gold)
    return tuple(
        entry for entry in entries if value and (key := _ledger_key(entry[0])) and (value in key or key in value)
    )


def _trimmed(text: str, span: tuple[int, int]) -> tuple[int, int]:
    """`span` shrunk to the characters `trim_candidate` keeps; an empty span where it keeps none (a removal)."""
    start, end = span
    kept = trim_candidate(text[start:end])
    if not kept:
        return start, start
    at = text.index(kept, start, end)
    return at, at + len(kept)


def captures(record: Mapping[str, object], benchmark: str) -> list[tuple[GoldSpan, tuple[int, int] | None]]:
    """Every gold span of a record, re-anchored as the eval reads it, with where the eval's anchor capture puts its
    replacement in the scrubbed text (None for a short, missing, ambiguous or runaway capture)."""
    text, scrubbed = str(record[TEXT_KEY]), str(record[SCRUBBED_KEY])
    gold = gold_spans_of(anchor_record_spans(record, benchmark))
    located: list[tuple[GoldSpan, tuple[int, int] | None]] = []
    for span, (prev_end, next_start) in zip(gold, neighbour_bounds(gold, len(text)), strict=True):
        _, start, end, _ = span
        captured, _ = capture_span(scrubbed, span_slot(text, start, end, prev_end, next_start))
        if captured is not None and is_runaway_capture(trim_candidate(scrubbed[captured[0] : captured[1]])):
            captured = None
        located.append((span, _trimmed(scrubbed, captured) if captured is not None else None))
    return located


def _find_near(text: str, value: str, around: int) -> tuple[int, int] | None:
    """The occurrence of `value` in `text` that starts nearest `around`."""
    if not value:
        return None
    starts = [match.start() for match in re.finditer(re.escape(value), text)]
    if not starts:
        return None
    start = min(starts, key=lambda at: abs(at - around))
    return start, start + len(value)


def _output_of(
    record: Mapping[str, object], span: GoldSpan, captured: tuple[int, int] | None, surrogate: str
) -> tuple[int, int] | None:
    """Where the surrogate of a gold span stands in the output: the capture when it holds the surrogate, else the
    surrogate's occurrence nearest the span's place (the eval took it from the ledger), else the capture."""
    scrubbed = str(record[SCRUBBED_KEY])
    written = trim_candidate(surrogate)
    if captured is not None and scrubbed[captured[0] : captured[1]] == written:
        return captured
    scale = len(scrubbed) / max(len(str(record[TEXT_KEY])), 1)
    return _find_near(scrubbed, written, round(span[1] * scale)) or captured


def locate(record: Mapping[str, object], benchmark: str, label: str, gold: str, surrogate: str) -> Located | None:
    """Where one replaced span sits: the occurrence of its gold value whose capture holds the surrogate (else the
    first one) and, in the output, the surrogate (see `_output_of`); None when the record has no such gold span."""
    candidates = [(span, out) for span, out in captures(record, benchmark) if span[0] == label and span[3] == gold]
    if not candidates:
        return None
    scrubbed = str(record[SCRUBBED_KEY])
    written = trim_candidate(surrogate)
    holding = [(span, out) for span, out in candidates if out is not None and scrubbed[out[0] : out[1]] == written]
    span, captured = (holding or candidates)[0]
    entries = overlapping_entries(gold, parse_ledger(record.get(RADAR_REPLACEMENTS_COLUMN)))
    return Located(span[1], span[2], _output_of(record, span, captured, surrogate), entries)


# --- HTML ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mark:
    """A highlighted range of a text, its colour and its tooltip."""

    start: int
    end: int
    color: str
    title: str = ""


def rgba(color: str, alpha: float = MARK_ALPHA) -> str:
    """A `#RRGGBB` colour as a CSS `rgba()` of the given opacity."""
    red, green, blue = (int(color[index : index + 2], 16) for index in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def window(text: str, start: int, end: int, *, context: int = CONTEXT_CHARS) -> tuple[int, int]:
    """About `context` characters each side of `[start, end)`, cut at whitespace so no word is split."""
    left, right = max(0, start - context), min(len(text), end + context)
    if left > 0 and (space := _SPACE_RE.search(text, left, start)) is not None:
        left = space.end()
    if right < len(text):
        spaces = [match.start() for match in _SPACE_RE.finditer(text, end, right)]
        right = spaces[-1] if spaces else right
    return left, right


def _code(text: object) -> str:
    return f'<span style="{CODE_STYLE}">{html.escape(str(text))}</span>'


def marked_html(text: str, marks: Sequence[Mark], *, bounds: tuple[int, int] | None = None) -> str:
    """`text` (or its `bounds` window, an ellipsis where it is cut) as HTML with the marks highlighted. A mark that
    overlaps an earlier one or lies outside the window is left out; an empty mark (a removal) shows as `EMPTY_MARK`."""
    left, right = bounds if bounds is not None else (0, len(text))
    parts = [ELLIPSIS if left > 0 else ""]
    at = left
    for mark in sorted(marks, key=lambda mark: (mark.start, -mark.end)):
        start, end = max(mark.start, left), min(mark.end, right)
        if start < at or end < start or (mark.end > mark.start and end == start):
            continue
        style = f"background:{rgba(mark.color)};border-radius:3px;padding:0 1px"
        shown = html.escape(text[start:end]) if end > start else EMPTY_MARK
        parts.append(html.escape(text[at:start]))
        parts.append(f'<span style="{style}" title="{html.escape(mark.title)}">{shown}</span>')
        at = end
    parts.append(html.escape(text[at:right]))
    parts.append(ELLIPSIS if right < len(text) else "")
    return "".join(parts)


def _panel(caption: str, body: str) -> str:
    return (
        f'<div><div style="{CAPTION_STYLE}">{html.escape(caption)}</div><div style="{PANEL_STYLE}">{body}</div></div>'
    )


def _chip(text: str, color: str, note: str) -> str:
    style = f"background:{rgba(color)};border-radius:3px;padding:0 3px;font-family:{MONO}"
    return f'<span style="{style}">{html.escape(text)}</span><sub style="{MUTED_STYLE}">{html.escape(note)}</sub>'


def short_reading(surrogate: object, gold: object, kind: str, profiles: Sequence[Mapping[str, str]]) -> str | None:
    """What a surrogate no piece of `radar_provenance.MIN_PIECE` characters explains is a part or code of, read as
    `read_surrogate`'s rules for short text read it; None when none applies."""
    text = rp.normalized(surrogate)
    if not text:
        return None
    owns = rp.own_values(kind, profiles)
    fields = [field for value, field in owns.items() if text in value and text != value]
    # A piece of the last name is also one of the full name; the field it was cut from is the one to name.
    named = [field for field in fields if field in rc.SWEEP_FIELDS_BY_KIND[kind]] or fields
    if len(text) >= rp.MIN_CODE_CHARS and named:
        return f"a piece of the profile's {', '.join(dict.fromkeys(named))}"
    original = rp.normalized(gold)
    if original and text != original and text in original and not text.isascii():
        return "a fragment of the original"
    if kind not in rp.CODE_KINDS:
        return None
    if fields := [field for value, field in rp.other_values(kind, profiles).items() if text in value]:
        return f"part of the profile's {', '.join(dict.fromkeys(fields))}"
    own_fields = set(rc.FIELDS_BY_KIND.get(kind, ()))
    codes = [
        f"{field} ({value})"
        for profile in profiles
        for field, value in profile.items()
        if field in rp.CODE_FIELDS and field not in own_fields and rp.is_code(text, value)
    ]
    return f"a code of the profile's {', '.join(dict.fromkeys(codes))}" if codes else None


def pieces_html(surrogate: object, gold: object, kind: str, profiles: Sequence[Mapping[str, str]]) -> str:
    """The surrogate's pieces as chips coloured by their source, each with the field it comes from."""
    pieces = rp.explain(surrogate, gold, kind, profiles)
    if not pieces:
        return f'<span style="{MUTED_STYLE}">no letters or digits</span>'
    chips = [
        _chip(piece.text, SOURCE_COLORS[piece.source], piece.field or SOURCE_NAMES[piece.source]) for piece in pieces
    ]
    unexplained = all(piece.source is None for piece in pieces)
    note = short_reading(surrogate, gold, kind, profiles) if unexplained else None
    return " ".join(chips) + (f' <span style="{MUTED_STYLE}">({html.escape(note)})</span>' if note else "")


def profile_html(profiles: Sequence[Mapping[str, str]], kind: str, used: Mapping[str, str | None]) -> str:
    """The document's profiles, one line each: the kind's own fields underlined, the fields a piece of the surrogate
    comes from (`used`, field to source) highlighted in the source's colour."""
    own_fields = set(rc.FIELDS_BY_KIND.get(kind, ()))
    lines = []
    for profile in profiles:
        cells = []
        for field, value in profile.items():
            style = "text-decoration:underline;font-weight:600" if field in own_fields else ""
            if field in used:
                style += f";background:{rgba(SOURCE_COLORS[used[field]])};border-radius:3px;padding:0 2px"
            cells.append(
                f'<span style="{style}"><span style="{MUTED_STYLE}">{html.escape(field)}:</span> '
                f"{html.escape(value)}</span>"
            )
        lines.append(" · ".join(cells))
    return "<br>".join(lines) if lines else f'<span style="{MUTED_STYLE}">no profile</span>'


def _value(row: Mapping[str, object], column: str) -> str:
    value = row.get(column)
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def card_html(row: Mapping[str, object], record: Mapping[str, object] | None, *, context: int = CONTEXT_CHARS) -> str:
    """One span not from the profile as a card (see the module docstring); `record` is its scrubbed record."""
    benchmark, kind = _value(row, rs.BENCHMARK), _value(row, rs.LABEL)
    gold, surrogate = _value(row, rs.GOLD), _value(row, rs.SURROGATE)
    provenance, edit = _value(row, rp.PROVENANCE), _value(row, rp.EDIT)
    # A span from the profile carries the conditioning's reading instead of a class; one that repeats the original
    # (`original_copies`) its verbatim share.
    verbatim = row.get(VERBATIM_SHARE)
    copied = isinstance(verbatim, float) and verbatim > 0
    family = rp.FAMILY_BY_CLASS.get(provenance) or (rp.ORIGINAL_KEPT if copied else "")
    color = rp.FAMILY_COLORS.get(family, UNREAD_COLOR)
    reading = (
        rp.CLASS_NAMES.get(provenance, provenance) if provenance else rc.CATEGORY_NAMES.get(_value(row, rc.OWN), "")
    )
    source_label = _value(row, rp.SOURCE_LABEL)
    where = f"{_value(row, rs.LANGUAGE)} · record {_value(row, rs.RECORD_ID)}"
    header = " · ".join(
        part
        for part in (
            html.escape(rc.benchmark_name(benchmark)),
            html.escape(rc.kind_name(kind)) + (f" (labelled {_code(source_label)})" if source_label else ""),
            f"<b>{html.escape(reading)}</b>" if reading else "",
            html.escape(rp.EDIT_NAMES.get(edit, edit)),
            f'<span style="{MUTED_STYLE}">{html.escape(where)}</span>',
        )
        if part
    )
    distance = row.get(rc.OWN_DISTANCE)
    values = (
        f"gold {_code(gold)} → surrogate {_code(surrogate)} · profile value "
        + (_code(_value(row, rc.EXPECTED)) if _value(row, rc.EXPECTED) else "none")
        + (f" · distance {float(distance):.2f}" if isinstance(distance, float) and not np.isnan(distance) else "")
        + (f" · {100.0 * verbatim:.0f} % of the original verbatim" if copied else "")
    )
    parts = [f"<div>{header}</div>", f"<div>{values}</div>"]
    if record is None:
        parts.append(f'<div style="{MUTED_STYLE}">record not found</div>')
        return f'<div style="{CARD_STYLE.format(color=color)}">{"".join(parts)}</div>'
    located = locate(record, benchmark, kind, gold, surrogate)
    text, scrubbed = str(record[TEXT_KEY]), str(record[SCRUBBED_KEY])
    if located is None:
        parts.append(f'<div style="{MUTED_STYLE}">gold span not found in the record</div>')
    else:
        original = marked_html(
            text,
            [Mark(located.start, located.end, GOLD_MARK_COLOR, "gold span")],
            bounds=window(text, located.start, located.end, context=context),
        )
        if located.output is None:
            output = f'<span style="{MUTED_STYLE}">the surrogate is not located in the output</span>'
        else:
            output = marked_html(
                scrubbed,
                [Mark(*located.output, color, "what the eval read as the surrogate")],
                bounds=window(scrubbed, *located.output, context=context),
            )
        parts.append(f'<div style="{GRID_STYLE}">{_panel("Original", original)}{_panel("PII-RADAR output", output)}</div>')
        edits = (
            "; ".join(
                f"{_code(original_text)} → {_code(replacement) if replacement else EMPTY_MARK}"
                for original_text, replacement, _ in located.entries
            )
            or f'<span style="{MUTED_STYLE}">no ledger pair overlaps the gold value</span>'
        )
        parts.append(f"<div>PII-RADAR's edit: {edits}</div>")
    profiles = rs.profiles_of(record.get(rs.PROFILES_COLUMN))
    used = {
        piece.field: piece.source
        for piece in rp.explain(surrogate, gold, kind, profiles)
        if piece.source in (rp.SOURCE_OWN, rp.SOURCE_OTHER) and piece.field is not None
    }
    parts.append(f"<div>Pieces: {pieces_html(surrogate, gold, kind, profiles)}</div>")
    parts.append(f'<div style="margin-top:4px">Profile: {profile_html(profiles, kind, used)}</div>')
    return f'<div style="{CARD_STYLE.format(color=color)}">{"".join(parts)}</div>'


def cards_html(rows: pd.DataFrame, records: Mapping[DocumentId, Mapping[str, object]]) -> str:
    """The cards of `rows`, in order."""
    return "".join(
        card_html(row, records.get((str(row[rs.BENCHMARK]), int(row[rs.RECORD_ID])))) for row in rows.to_dict("records")
    )


def summary_html(rows: pd.DataFrame, *, total: int, by: Sequence[str] = CELL, top: int = TOP_CELLS) -> str:
    """One line on a selection: its spans, their share of every span not from the profile, its largest cells."""
    if rows.empty:
        return f'<p style="{MUTED_STYLE}">No spans.</p>'
    names = {rs.BENCHMARK: rc.benchmark_name, rs.LABEL: rc.kind_name, rp.PROVENANCE: rp.CLASS_NAMES.get}
    cells = rows.groupby(list(by)).size().sort_values(ascending=False).head(top)
    shown = []
    for cell, count in cells.items():
        cell = cell if isinstance(cell, tuple) else (cell,)
        name = " · ".join(str(names.get(column, str)(value) or value) for column, value in zip(by, cell))
        shown.append(f"{html.escape(name)} {count:,d}")
    return (
        f'<p style="font-family:{FONT}"><b>{len(rows):,d}</b> spans, {100.0 * len(rows) / max(total, 1):.1f} % of the '
        f"spans not from the profile. Largest: {'; '.join(shown)}.</p>"
    )


def _category(row: Mapping[str, object]) -> str:
    return rc.merge_category(_value(row, rc.OWN))


def legend_html() -> str:
    """The colours of a whole-document view."""
    chips = [
        _chip(DOCUMENT_CATEGORY_NAMES[category], rc.CATEGORY_COLORS[category], "") for category in rc.MERGED_CATEGORIES
    ]
    chips.append(_chip("not read by the check", UNREAD_COLOR, ""))
    return f'<div style="font-family:{FONT};font-size:12px">{" ".join(chips)}</div>'


def document_html(record: Mapping[str, object], benchmark: str, rows: pd.DataFrame) -> str:
    """A whole document, original beside PII-RADAR's output, every gold span marked: by the conditioning's reading of its
    surrogate when the check read it (`rows`, from `document_rows`), in grey when it did not (another kind, a span
    PII-RADAR kept). The tooltips give the kind, the benchmark's label, the surrogate and the class."""
    text, scrubbed = str(record[TEXT_KEY]), str(record[SCRUBBED_KEY])
    source_labels = {
        (str(span.get("label")), str(span.get("value", "")).strip()): span.get(SOURCE_LABEL_KEY)
        for span in anchor_record_spans(record, benchmark).get(SPANS_KEY) or ()
    }
    pending: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows.to_dict("records"):
        pending[(_value(row, rs.LABEL), _value(row, rs.GOLD))].append(row)
    originals: list[Mark] = []
    outputs: list[Mark] = []
    reds: Counter[str] = Counter()
    for span, captured in captures(record, benchmark):
        label, start, end, value = span
        source_label = source_labels.get((label, value))
        named = f"{rc.kind_name(label)}" + (f" ({source_label})" if source_label else "")
        queue = pending.get((label, value))
        if not queue:
            originals.append(Mark(start, end, UNREAD_COLOR, f"{named}: not read by the check"))
            continue
        row = queue.pop(0)
        category, raw = _category(row), _value(row, rc.OWN)
        provenance = _value(row, rp.PROVENANCE)
        if category == rc.UNRELATED:
            reds[provenance] += 1
        title = f"{named}: {value} → {_value(row, rs.SURROGATE)} · {rc.CATEGORY_NAMES.get(raw, raw)}" + (
            f" · {rp.CLASS_NAMES.get(provenance, provenance)}" if category == rc.UNRELATED and provenance else ""
        )
        color = rc.CATEGORY_COLORS.get(category, UNREAD_COLOR)
        originals.append(Mark(start, end, color, title))
        output = _output_of(record, span, captured, _value(row, rs.SURROGATE))
        if output is not None:
            outputs.append(Mark(*output, color, title))
    classes = ", ".join(
        f"{rp.CLASS_NAMES.get(name, name)} {count}" for name, count in reds.most_common() if name and count
    )
    head = (
        f"<div><b>{html.escape(rc.benchmark_name(benchmark))}</b> · {len(rows)} spans read by the check, "
        f"{sum(reds.values())} not from the profile" + (f" ({html.escape(classes)})" if classes else "") + "</div>"
    )
    profiles = rs.profiles_of(record.get(rs.PROFILES_COLUMN))
    grid = (
        f'<div style="{GRID_STYLE}">{_panel("Original", marked_html(text, originals))}'
        f"{_panel('PII-RADAR output', marked_html(scrubbed, outputs))}</div>"
    )
    return (
        f'<div style="{CARD_STYLE.format(color=UNREAD_COLOR)}">{head}{legend_html()}{grid}'
        f"<div>Profile: {profile_html(profiles, '', {})}</div></div>"
    )
