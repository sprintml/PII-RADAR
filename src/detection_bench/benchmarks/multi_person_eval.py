"""What a rewriter did to the documents that name several people, read person by person.

A one-profile PII-RADAR rewrites every person of a document towards the same sampled identity, so two people's names
become one name and two e-mails one e-mail. The `multiperson` revision reads `config.prefix_profiles` profiles per
prefix, one per line: person k (order of first mention) is rewritten towards line (k-1) mod n + 1 and the lines no
person reaches hold pool draws. This module measures whether that happens, on the documents the persons count
(`persons.load_frames`) says hold two or more people, with the single-person documents of the same benchmarks as the
control.

Per gold span the outcome and surrogate are the span eval's own (`radar.classify_span` behind the same value-track
`missed` reading as `eval.SpanAccumulator`), so the kept / removed / regenerated shares agree with the eval tables.
On top of that every span gets

- its *person*: for a name span, the containment group its tokens fall into (`persons.group_names`), numbered by the
  group's first mention; a non-name span has none, since the benchmarks' gold attributes no value to anyone;
- its *line*: which of the document's profile lines the surrogate was written from (`radar_conditioning.match_profile`
  against each line alone, exact or reformatted), none when no line states it.

Per document the module then reads *collapse* -- for every identity kind with two or more distinct gold values among
the spans that survived as a value (kept or regenerated), whether fewer distinct values remain after the rewrite --
the *persons before and after* the rewrite -- over the clean, ledger-resolved name spans only, the gold's mentions and
the same mentions with each surrogate in place, grouped by the same containment rule, so a rewrite that gives two
people one name reads as one person -- and the person
geometry: how many lines the name surrogates were drawn from, whether every person's mentions sit on one line, whether
two persons share a line, and whether person k sits on line k. Tables are cached per scrubbed file as parquet under
`CACHE_DIR` with the source stamp in the schema metadata, like `replaced_spans`.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..common.env import DATA_UNIVERSE
from ..common.jsonl import read_jsonl
from ..common.paths import BENCHMARK_EVAL_DIR, split_scrubbed_stem
from ..common.scrubber_names import is_rewrite_scrubber
from ..random_split.leak_metrics import RecordView, ScrubbedFileAccumulator, ValueMatcher
from . import persons as ps
from . import radar_conditioning as rc
from . import replaced_spans as rs
from .eval import EVAL_VERSION, PARTIAL_SUFFIX, ScrubbedIndex, source_stamp, value_verdict
from .gold_anchor import anchor_record
from .radar import (
    AMBIGUOUS,
    KEPT,
    REGENERATED,
    RecordLedger,
    classify_span,
    ledger_of,
    neighbour_bounds,
    normalize,
    span_slot,
)
from .registry import classify_benchmark_dir

# Bump when a column or a reading changes; every cached table is then rebuilt.
TABLE_VERSION: Final = 3
CACHE_DIR: Final = BENCHMARK_EVAL_DIR / "multi_person"
SPANS_SUFFIX: Final = ".spans.parquet"
DOCUMENTS_SUFFIX: Final = ".documents.parquet"
HEADER_KEY: Final = b"multi_person_eval"

BENCHMARK: Final = "benchmark"
SCRUBBER: Final = "scrubber"
SAMPLE_ID: Final = "sample_id"
RECORD_ID: Final = "record_id"
PERSONS: Final = "persons"
SUBSET: Final = "subset"
MULTI: Final = "multi"
SINGLE: Final = "single"
LANGUAGE: Final = "language"
LABEL: Final = "label"
VALUE: Final = "value"
START: Final = "start"
OUTCOME: Final = "outcome"
SURROGATE: Final = "surrogate"
PERSON: Final = "person"
LINE: Final = "line"
LINE_CATEGORY: Final = "line_category"
LINES: Final = "lines"
SPAN_COLUMNS: Final = (
    BENCHMARK, SCRUBBER, SAMPLE_ID, RECORD_ID, PERSONS, LANGUAGE, LABEL, VALUE, START, OUTCOME, SURROGATE, PERSON,
    LINE, LINE_CATEGORY,
)

SPANS: Final = "spans"
# The people the gold names and the rewritten text names, both over the judged name spans (`judged_name`): counted
# like `persons` from the gold mentions, and from the same mentions with their surrogates in place.
PERSONS_BEFORE: Final = "persons_before"
PERSONS_AFTER: Final = "persons_after"
NAME_MENTIONS: Final = "name_mentions"
NAMES_ATTRIBUTED: Final = "names_attributed"
LINES_USED: Final = "lines_used"
PERSONS_ATTRIBUTED: Final = "persons_attributed"
PERSONS_ON_ONE_LINE: Final = "persons_on_one_line"
PERSONS_IN_ORDER: Final = "persons_in_order"
LINES_SHARED: Final = "lines_shared"
# `<kind>_before` / `<kind>_after`: distinct values of the kind before and after the rewrite, over the spans that
# survived as a value; `<kind>_collapsed` when fewer remain.
BEFORE: Final = "before"
AFTER: Final = "after"
COLLAPSED: Final = "collapsed"
COLLAPSE_KINDS: Final = (ps.NAME_LABEL, *ps.IDENTITY_KINDS)
DOCUMENT_COLUMNS: Final = (
    BENCHMARK, SCRUBBER, SAMPLE_ID, RECORD_ID, PERSONS, PERSONS_BEFORE, PERSONS_AFTER, LANGUAGE, LINES, SPANS, KEPT, REGENERATED,
    NAME_MENTIONS,
    NAMES_ATTRIBUTED, LINES_USED, PERSONS_ATTRIBUTED, PERSONS_ON_ONE_LINE, PERSONS_IN_ORDER, LINES_SHARED,
    *(f"{kind}_{part}" for kind in COLLAPSE_KINDS for part in (BEFORE, AFTER, COLLAPSED)),
)

# The match categories that say a surrogate was written from a line: the line states the value, or its
# reformatting. A near copy is a garbled spelling and is left to the conditioning tables.
ATTRIBUTED_CATEGORIES: Final = frozenset({rc.EXACT, rc.REFORMATTED})
NO_LINE: Final = 0
# The outcomes under which a span still stands for a value after the rewrite.
VALUE_OUTCOMES: Final = frozenset({KEPT, REGENERATED})
# The kinds a line can be read off; a kind without a profile field has no line.
LINE_KINDS: Final = frozenset(rc.FIELDS_BY_KIND)
COLLAPSE_KIND_BY_LABEL: Final = MappingProxyType({ps.NAME_LABEL: ps.NAME_LABEL, **ps.IDENTITY_KIND_BY_LABEL})


# --- Persons -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PersonIndex:
    """A document's people in order of first mention, and the name-token sets that stand for each of them."""

    tokens_by_person: tuple[tuple[frozenset[str], ...], ...]

    @property
    def persons(self) -> int:
        return len(self.tokens_by_person)

    def person_of(self, value: str) -> int | None:
        """The 1-based person a name value belongs to: the first person one of whose token sets contains it."""
        tokens = ps.name_tokens(value)
        if not tokens:
            return None
        for index, token_sets in enumerate(self.tokens_by_person, start=1):
            if any(ps._contained(tokens, kept) for kept in token_sets):
                return index
        return None


def person_index(spans: Iterable[Mapping[str, object]], text: str) -> PersonIndex:
    """The people the gold names, numbered by first mention.

    Every whole name kept by `persons.group_names` is a person; the single parts kept per slot pair up across the
    slots in order (the i-th given name and the i-th surname are one person), which is how `NameGroups.persons`
    counts them. A person's rank is its earliest mention among the mentions that fall into it.
    """
    mentions = ps.name_mentions(spans, text)
    groups = ps.group_names(mentions)

    def first_mention(tokens: frozenset[str]) -> int:
        return next((i for i, mention in enumerate(mentions) if ps._contained(mention.tokens, tokens)), len(mentions))

    token_sets: list[tuple[frozenset[str], ...]] = [(name.tokens,) for name in groups.names]
    # `group_names` keeps a slot's parts largest first; pairing across slots goes by mention order instead.
    slots = [sorted(found, key=lambda part: first_mention(part.tokens)) for found in groups.parts.values()]
    for rank in range(max(map(len, slots), default=0)):
        token_sets.append(tuple(found[rank].tokens for found in slots if rank < len(found)))
    order = sorted(
        range(len(token_sets)), key=lambda index: (min(map(first_mention, token_sets[index]), default=0), index)
    )
    return PersonIndex(tuple(token_sets[index] for index in order))


# --- Lines ---------------------------------------------------------------------------------------------------


def profile_lines(record: Mapping[str, object]) -> list[dict[str, str]]:
    """The profiles the document was conditioned on, one per line of its first piece's prefix.

    A long document is scrubbed in several pieces, each with its own prefix; the pieces of one document are drawn in
    one batch under one generator, so their lines differ. The first piece's lines are the reading: a document the
    persons count sees is short enough to be one piece in practice.
    """
    raw = record.get(rs.PROFILES_COLUMN)
    if raw is None or raw == "":
        return []
    try:
        texts = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return []
    if not isinstance(texts, list) or not texts:
        return []
    return [rs.parse_profile(line) for line in str(texts[0]).split(rs.PROFILE_PREFIX_SEPARATOR) if line]


def attribute_line(
    surrogate: str, label: str, lines: Sequence[Mapping[str, str]], *, language: str | None = None
) -> tuple[int, str | None]:
    """`(line, category)`: the 1-based line whose field the surrogate was written from, `NO_LINE` when none states
    it. Each line is matched alone; of several that do, the first wins (two lines sharing a city, say)."""
    if label not in LINE_KINDS or not lines:
        return NO_LINE, None
    for index, line in enumerate(lines, start=1):
        match = rc.match_profile(surrogate, label, [line], language=language)
        if match.category in ATTRIBUTED_CATEGORIES:
            return index, match.category
    return NO_LINE, rc.match_profile(surrogate, label, list(lines), language=language).category


# --- One record ----------------------------------------------------------------------------------------------


def _missed_values(matcher: ValueMatcher, view: RecordView) -> set[tuple[str, str]]:
    """The `(label, value)` pairs whose value survives in the scrubbed text (`SpanAccumulator`'s value track)."""
    index = ScrubbedIndex(view.view)
    missed: set[tuple[str, str]] = set()
    for label, _, _, value in view.gold_spans:
        key = (label, value)
        if key in missed:
            continue
        if value_verdict(matcher, view.scrubbed, view.view, index, label, value).leaked:
            missed.add(key)
    return missed


def span_rows(
    matcher: ValueMatcher, view: RecordView, *, context: Mapping[str, object], people: PersonIndex
) -> list[dict[str, object]]:
    """One row per gold span of the record: the span eval's outcome and surrogate, the person and the line."""
    gold = view.gold_spans
    if not gold:
        return []
    entries = ledger_of(view.record)
    ledger = RecordLedger(matcher, entries) if entries is not None else None
    missed = _missed_values(matcher, view)
    lines = profile_lines(view.record)
    language = view.record.get(LANGUAGE)
    language = str(language) if language else None
    rows = []
    for (label, start, end, value), (prev_end, next_start) in zip(gold, neighbour_bounds(gold, len(view.text))):
        verdict = classify_span(
            label=label,
            value=value,
            value_missed=(label, value) in missed,
            scrubbed=view.scrubbed,
            slot=span_slot(view.text, start, end, prev_end, next_start),
            ledger=ledger,
        )
        person = people.person_of(value) if label == ps.NAME_LABEL else None
        line, category = (
            attribute_line(verdict.surrogate, label, lines, language=language)
            if verdict.outcome == REGENERATED
            else (NO_LINE, None)
        )
        rows.append(
            {
                **context,
                LABEL: label,
                VALUE: value,
                START: start,
                OUTCOME: verdict.outcome,
                SURROGATE: verdict.surrogate,
                PERSON: person,
                LINE: line,
                LINE_CATEGORY: category,
            }
        )
    return rows


def clean_name(value: str) -> bool:
    """Whether a gold name value is a name and nothing else: one line, no digit, `@` or URL, not a phrase.

    A Privasis value such as `Aileth Jørgensen, +45 31 72 84 56` or `Katen Sok (Member #811)` holds a name and other
    PII in one span; no single replacement aligns to it, so it is left out of the person counts rather than read.
    """
    text = str(value or "").strip()
    return (
        "\n" not in text
        and not ps.NOT_A_NAME_RE.search(text)
        and not ps.URL_RE.search(text)
        and ps.name_values(text) == (text,)
    )


def surrogate_name(surrogate: str) -> str:
    """The name part of a surrogate: its first line without the words that carry a digit, `@` or URL.

    A rewrite sometimes runs a name into the next field (`7 Ignaz Hell`, `Esme Esplin\nStarling Junction 4`,
    `Daisy Spearedspearebf@nba.com`); the name it wrote still counts. What is left may hold no name (`I`, an e-mail),
    and then the mention names nobody.
    """
    line = str(surrogate or "").strip().split("\n", 1)[0]
    words = [word for word in line.split() if not ps.NOT_A_NAME_RE.search(word) and not ps.URL_RE.search(word)]
    return " ".join(words)


def judged_name(row: Mapping[str, object]) -> bool:
    """Whether a name span enters the person counts: a clean gold name whose outcome the ledger resolved."""
    return row[LABEL] == ps.NAME_LABEL and row[OUTCOME] != AMBIGUOUS and clean_name(str(row[VALUE]))


def persons_before_after(
    spans: Iterable[Mapping[str, object]], text: str, rows: Sequence[Mapping[str, object]]
) -> tuple[int, int]:
    """`(before, after)`: the people the judged name spans name in the gold, and in the rewritten text.

    Both counts group mentions as `persons.count_persons` does, over the same spans, so they compare one to one; the
    gold's offsets order the mentions and fuse adjacent parts. After the rewrite a kept span holds its value, a
    regenerated one its surrogate's name part (`surrogate_name`), and a removed or placeholder span names nobody.
    """
    row_by_span = {(int(row[START]), str(row[VALUE])): row for row in rows if judged_name(row)}
    before, after = [], []
    for span in spans:
        if span.get(LABEL) != ps.NAME_LABEL or span.get(START) is None:
            continue
        row = row_by_span.get((int(span[START]), str(span.get(VALUE) or "")))  # type: ignore[call-overload]
        if row is None:
            continue
        before.append(span)
        if row[OUTCOME] == KEPT:
            after.append(span)
        elif row[OUTCOME] == REGENERATED and (name := surrogate_name(str(row[SURROGATE]))):
            after.append({**span, VALUE: name})
    return ps.count_persons(ps.name_mentions(before, text)), ps.count_persons(ps.name_mentions(after, text))


def _collapse(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Distinct values before and after the rewrite per collapse kind, over the spans that still stand for a value."""
    before: dict[str, set[str]] = defaultdict(set)
    after: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        kind = COLLAPSE_KIND_BY_LABEL.get(str(row[LABEL]))
        if kind is None or row[OUTCOME] not in VALUE_OUTCOMES:
            continue
        label, value = str(row[LABEL]), str(row[VALUE])
        before[kind].add(normalize(value, label))
        after[kind].add(normalize(str(row[SURROGATE]) if row[OUTCOME] == REGENERATED else value, label))
    counts: dict[str, object] = {}
    for kind in COLLAPSE_KINDS:
        n_before, n_after = len(before[kind]), len(after[kind])
        counts[f"{kind}_{BEFORE}"] = n_before
        counts[f"{kind}_{AFTER}"] = n_after
        counts[f"{kind}_{COLLAPSED}"] = n_after < n_before if n_before >= 2 else None
    return counts


def document_row(
    rows: Sequence[Mapping[str, object]],
    *,
    context: Mapping[str, object],
    people: PersonIndex,
    lines: int,
    counts: tuple[int, int],
) -> dict[str, object]:
    """The document's person geometry and collapse counts from its span rows; `counts` is `persons_before_after`."""
    names = [row for row in rows if row[LABEL] == ps.NAME_LABEL and row[PERSON] is not None]
    attributed = [row for row in names if row[LINE] != NO_LINE]
    lines_by_person: dict[int, set[int]] = defaultdict(set)
    for row in attributed:
        lines_by_person[int(row[PERSON])].add(int(row[LINE]))
    on_one_line = [person for person, found in lines_by_person.items() if len(found) == 1]
    in_order = [
        person
        for person in on_one_line
        if lines and next(iter(lines_by_person[person])) == (person - 1) % lines + 1
    ]
    line_owners: dict[int, set[int]] = defaultdict(set)
    for person, found in lines_by_person.items():
        for line in found:
            line_owners[line].add(person)
    return {
        **context,
        PERSONS_BEFORE: counts[0],
        PERSONS_AFTER: counts[1],
        LINES: lines,
        SPANS: len(rows),
        KEPT: sum(row[OUTCOME] == KEPT for row in rows),
        REGENERATED: sum(row[OUTCOME] == REGENERATED for row in rows),
        NAME_MENTIONS: len(names),
        NAMES_ATTRIBUTED: len(attributed),
        LINES_USED: len({int(row[LINE]) for row in attributed}),
        PERSONS_ATTRIBUTED: len(lines_by_person),
        PERSONS_ON_ONE_LINE: len(on_one_line),
        PERSONS_IN_ORDER: len(in_order),
        LINES_SHARED: sum(len(owners) > 1 for owners in line_owners.values()),
        **_collapse(rows),
    }


@dataclass(frozen=True)
class Tables:
    """The span and document tables of one or more scrubbed files."""

    spans: pd.DataFrame
    documents: pd.DataFrame


def _benchmark_and_scrubber(path: Path) -> tuple[str, str]:
    benchmark = path.parent.name
    if classify_benchmark_dir(benchmark) is None:
        raise ValueError(f"{path} is not under a benchmark directory")
    _, scrubber = split_scrubbed_stem(path)
    if not is_rewrite_scrubber(scrubber):
        raise ValueError(f"{scrubber} is not a rewriter: its output replaces nothing")
    return benchmark, scrubber


def collect(path: Path, *, positions: Mapping[int, int] | None = None) -> Tables:
    """The tables of one scrubbed benchmark file.

    `positions` maps the zero-based rows to read to their persons count (`persons.load_frames`); every row is read
    when it is None, and a row's persons are then counted here.
    """
    path = Path(path)
    benchmark, scrubber = _benchmark_and_scrubber(path)
    matcher = ValueMatcher()
    accumulator = ScrubbedFileAccumulator(path, max_examples=0)
    span_rows_out: list[dict[str, object]] = []
    document_rows: list[dict[str, object]] = []
    for record_id, record in enumerate(read_jsonl(path)):
        if positions is not None and record_id not in positions:
            continue
        anchored, _changes = anchor_record(record, benchmark)
        view = accumulator.add(anchored)
        if view is None:
            continue
        gold_spans = anchored.get("spans") or ()
        people = person_index(gold_spans, view.text)
        persons = positions[record_id] if positions is not None else people.persons
        language = record.get(LANGUAGE)
        context = {
            BENCHMARK: benchmark,
            SCRUBBER: scrubber,
            SAMPLE_ID: str(record.get(SAMPLE_ID) or record.get("user_id") or record_id),
            RECORD_ID: record_id,
            PERSONS: persons,
            LANGUAGE: str(language) if language else None,
        }
        rows = span_rows(matcher, view, context=context, people=people)
        span_rows_out.extend(rows)
        document_rows.append(
            document_row(
                rows,
                context=context,
                people=people,
                lines=len(profile_lines(record)),
                counts=persons_before_after(gold_spans, view.text, rows),
            )
        )
    return Tables(
        spans=pd.DataFrame(span_rows_out, columns=list(SPAN_COLUMNS)),
        documents=pd.DataFrame(document_rows, columns=list(DOCUMENT_COLUMNS)),
    )


# --- Cache ---------------------------------------------------------------------------------------------------


def _header(source: Path, positions: Mapping[int, int] | None) -> dict[str, object]:
    return {
        "table_version": TABLE_VERSION,
        "eval_version": EVAL_VERSION,
        "data_universe": DATA_UNIVERSE,
        "source": source_stamp(source),
        "rows": None if positions is None else len(positions),
        "persons_version": ps.PERSONS_VERSION,
    }


def cache_paths(scrubbed_path: Path, cache_dir: Path = CACHE_DIR) -> tuple[Path, Path]:
    benchmark, scrubber = _benchmark_and_scrubber(Path(scrubbed_path))
    return cache_dir / f"{benchmark}.{scrubber}{SPANS_SUFFIX}", cache_dir / f"{benchmark}.{scrubber}{DOCUMENTS_SUFFIX}"


def _write(frame: pd.DataFrame, target: Path, header: Mapping[str, object]) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = {**(table.schema.metadata or {}), HEADER_KEY: json.dumps(header).encode("utf-8")}
    target.parent.mkdir(parents=True, exist_ok=True)
    partial_path = target.with_name(target.name + PARTIAL_SUFFIX)
    pq.write_table(table.replace_schema_metadata(metadata), partial_path)
    os.replace(partial_path, target)


def _cached_header(target: Path) -> dict[str, object] | None:
    if not target.exists():
        return None
    raw = (pq.read_schema(target).metadata or {}).get(HEADER_KEY)
    return json.loads(raw) if raw is not None else None


def is_cached(
    scrubbed_path: Path, *, positions: Mapping[int, int] | None = None, cache_dir: Path = CACHE_DIR
) -> bool:
    """Whether both tables were built from the file's current bytes, under the current rules, over the same rows."""
    expected = _header(Path(scrubbed_path), positions)
    return all(_cached_header(target) == expected for target in cache_paths(scrubbed_path, cache_dir))


def collect_and_write(
    scrubbed_path: Path, *, positions: Mapping[int, int] | None = None, cache_dir: Path = CACHE_DIR
) -> None:
    tables = collect(scrubbed_path, positions=positions)
    header = _header(Path(scrubbed_path), positions)
    spans_path, documents_path = cache_paths(scrubbed_path, cache_dir)
    _write(tables.spans, spans_path, header)
    _write(tables.documents, documents_path, header)


def _read(target: Path) -> pd.DataFrame:
    return pq.read_table(target).to_pandas()


def population(frame: pd.DataFrame) -> dict[str, dict[int, int]]:
    """Per benchmark, the zero-based row of every document the persons frame counts, with its persons."""
    return {
        str(benchmark): dict(zip(rows[ps.POSITION].astype(int), rows[ps.PERSONS].astype(int)))
        for benchmark, rows in frame.groupby(ps.BENCHMARK, sort=False)
    }


def load_many(
    paths: Sequence[Path],
    positions_by_benchmark: Mapping[str, Mapping[int, int]] | None = None,
    *,
    workers: int = 1,
    force: bool = False,
    cache_dir: Path = CACHE_DIR,
) -> Tables:
    """The tables of every file, concatenated; a file whose tables are missing or stale is built first."""
    paths = [Path(path) for path in paths]
    positions = {
        path: None if positions_by_benchmark is None else positions_by_benchmark.get(path.parent.name, {})
        for path in paths
    }
    stale = [path for path in paths if force or not is_cached(path, positions=positions[path], cache_dir=cache_dir)]
    if stale:
        job = partial(_build, cache_dir=cache_dir)
        tasks = [(path, positions[path]) for path in stale]
        if workers > 1 and len(stale) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(job, tasks))
        else:
            for task in tasks:
                job(task)
    spans, documents = [], []
    for path in paths:
        spans_path, documents_path = cache_paths(path, cache_dir)
        spans.append(_read(spans_path))
        documents.append(_read(documents_path))
    return Tables(
        spans=pd.concat(spans, ignore_index=True) if spans else pd.DataFrame(columns=list(SPAN_COLUMNS)),
        documents=pd.concat(documents, ignore_index=True)
        if documents
        else pd.DataFrame(columns=list(DOCUMENT_COLUMNS)),
    )


def _build(task: tuple[Path, Mapping[int, int] | None], *, cache_dir: Path) -> None:
    path, positions = task
    collect_and_write(path, positions=positions, cache_dir=cache_dir)


# --- Tables --------------------------------------------------------------------------------------------------


def with_subset(frame: pd.DataFrame, *, min_persons: int = 2) -> pd.DataFrame:
    """The frame with a `subset` column: `multi` for the documents naming `min_persons` or more people."""
    return frame.assign(**{SUBSET: frame[PERSONS].ge(min_persons).map({True: MULTI, False: SINGLE})})


def outcome_shares(spans: pd.DataFrame, *, min_persons: int = 2) -> pd.DataFrame:
    """Per benchmark, scrubber and subset: the share of gold spans under each outcome."""
    frame = with_subset(spans, min_persons=min_persons)
    counts = frame.groupby([BENCHMARK, SCRUBBER, SUBSET, OUTCOME], observed=True).size().unstack(OUTCOME, fill_value=0)
    counts = counts.reindex(columns=[KEPT, "removed", "placeholder", REGENERATED, AMBIGUOUS], fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0).assign(spans=counts.sum(axis=1)).reset_index()


def collapse_shares(documents: pd.DataFrame, *, min_persons: int = 2) -> pd.DataFrame:
    """Per benchmark, scrubber, subset and kind: among the documents with two or more distinct values of the kind,
    the share where fewer remain after the rewrite, and the mean ratio of distinct values after to before."""
    frame = with_subset(documents, min_persons=min_persons)
    rows = []
    for (benchmark, scrubber, subset), group in frame.groupby([BENCHMARK, SCRUBBER, SUBSET], observed=True):
        for kind in COLLAPSE_KINDS:
            judged = group[group[f"{kind}_{BEFORE}"].ge(2)]
            if judged.empty:
                continue
            ratio = judged[f"{kind}_{AFTER}"] / judged[f"{kind}_{BEFORE}"]
            rows.append(
                {
                    BENCHMARK: benchmark,
                    SCRUBBER: scrubber,
                    SUBSET: subset,
                    "kind": kind,
                    "documents": len(judged),
                    "collapsed": float(judged[f"{kind}_{COLLAPSED}"].astype(float).mean()),
                    "distinct_ratio": float(ratio.mean()),
                }
            )
    return pd.DataFrame(rows, columns=[BENCHMARK, SCRUBBER, SUBSET, "kind", "documents", "collapsed", "distinct_ratio"])


PRESERVED: Final = "preserved"
MERGED: Final = "merged"
SPLIT: Final = "split"
PERSONS_RATIO: Final = "persons_ratio"
# Persons counts at or above this read as one bin in `persons_crosstab`.
PERSONS_CAP: Final = 5


def persons_shares(documents: pd.DataFrame, *, min_persons: int = 2) -> pd.DataFrame:
    """Per benchmark, scrubber and subset (by `persons_before`, the judged spans' count): the mean people before
    and after the rewrite, the share of documents
    whose count is preserved, merged (fewer after) or split (more after), and the mean ratio after to before."""
    judged = documents[documents[PERSONS_BEFORE].ge(1)]
    frame = judged.assign(**{SUBSET: judged[PERSONS_BEFORE].ge(min_persons).map({True: MULTI, False: SINGLE})})
    before, after = frame[PERSONS_BEFORE].astype(float), frame[PERSONS_AFTER].astype(float)
    frame = frame.assign(
        **{
            PRESERVED: after.eq(before),
            MERGED: after.lt(before),
            SPLIT: after.gt(before),
            PERSONS_RATIO: after / before,
        }
    )
    grouped = frame.groupby([BENCHMARK, SCRUBBER, SUBSET], observed=True)
    return (
        grouped.agg(
            documents=(PERSONS_BEFORE, "size"),
            persons_before=(PERSONS_BEFORE, "mean"),
            persons_after=(PERSONS_AFTER, "mean"),
            preserved=(PRESERVED, "mean"),
            merged=(MERGED, "mean"),
            split=(SPLIT, "mean"),
            persons_ratio=(PERSONS_RATIO, "mean"),
        )
        .reset_index()
    )


def persons_crosstab(
    documents: pd.DataFrame, scrubber: str, *, cap: int = PERSONS_CAP, shares: bool = True
) -> pd.DataFrame:
    """Persons before (rows) against persons after (columns) for one scrubber, as row shares (`shares`) or document
    counts; counts at or above `cap` fall into one bin."""

    def binned(column: str) -> pd.Series:
        values = documents[column].astype(int).clip(upper=cap)
        return values.map(lambda count: f"{cap}+" if count >= cap else str(count))

    chosen = documents[documents[SCRUBBER].eq(scrubber) & documents[PERSONS_BEFORE].ge(1)]
    table = pd.crosstab(
        binned(PERSONS_BEFORE)[chosen.index], binned(PERSONS_AFTER)[chosen.index], normalize="index" if shares else False
    )
    order = [str(count) for count in range(cap)] + [f"{cap}+"]
    return table.reindex(index=[o for o in order if o in table.index], columns=[o for o in order if o in table.columns])


def geometry_shares(documents: pd.DataFrame, *, min_persons: int = 2) -> pd.DataFrame:
    """Per benchmark and scrubber over the multi-person documents whose name surrogates were attributed to a line:
    the share of name mentions attributed, the mean lines used, and the shares of persons on one line, of persons
    on their own line (k -> line k) and of documents where two persons share a line."""
    frame = with_subset(documents, min_persons=min_persons)
    rows = []
    for (benchmark, scrubber), group in frame[frame[SUBSET].eq(MULTI)].groupby([BENCHMARK, SCRUBBER], observed=True):
        judged = group[group[PERSONS_ATTRIBUTED].ge(1)]
        mentions = int(group[NAME_MENTIONS].sum())
        persons_attributed = int(judged[PERSONS_ATTRIBUTED].sum())
        rows.append(
            {
                BENCHMARK: benchmark,
                SCRUBBER: scrubber,
                "documents": len(group),
                "attributed_documents": len(judged),
                "names_attributed": float(group[NAMES_ATTRIBUTED].sum() / mentions) if mentions else float("nan"),
                "lines_used": float(judged[LINES_USED].mean()) if len(judged) else float("nan"),
                "persons_on_one_line": float(judged[PERSONS_ON_ONE_LINE].sum() / persons_attributed)
                if persons_attributed
                else float("nan"),
                "persons_in_order": float(judged[PERSONS_IN_ORDER].sum() / persons_attributed)
                if persons_attributed
                else float("nan"),
                "documents_sharing_a_line": float(judged[LINES_SHARED].ge(1).mean()) if len(judged) else float("nan"),
            }
        )
    return pd.DataFrame(rows)
