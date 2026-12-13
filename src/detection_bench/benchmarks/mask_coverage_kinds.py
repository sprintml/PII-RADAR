"""Per-kind gold coverage of a source selection: the masking tables' recall split by gold kind.

`mask_coverage.record_counts` scores a record's selection against all of its gold at once: the gold spans and the
lexical gold tokens it covers, strictly (every substantive character selected) or relaxed (any), once the ignored
regions and, under the `ignore` generic-word policy only, the generic words inside gold are set aside. `record_kind_counts` repeats that scoring with each gold
span's label kept, so the same recall can be read per kind. It replays the gold, ignored regions, generic words,
lexical tokens and selected positions of `record_counts` step for step and must stay in step with it: the tests check
that the per-kind counts sum to the pooled ones when no interval carries two labels.

An interval annotated with two labels counts once under each, so the per-kind denominators can sum to more than the
pooled `gold_span`. Precision is not split: PII-RADAR's gate, like any untyped selection, names no kind, so a selection
outside gold belongs to none.

`evaluate_file` caches one file's counts per evidence track next to the selection caches, keyed on the selection
policy (`selection.policy_info`, so a change to the scoring code invalidates both), this module's source, the file's
stamp, the kind scope and, for a copy-gate system, the copy threshold.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from uuid import uuid4

import pandas as pd

from ..common.latex import BEST_MAX, BY_ROW, PAPER_STYLE, format_cells, latex_table
from ..common.paths import split_scrubbed_stem
from .entity_replacement import lexical_tokens, substantive
from .generic_tokens import scored_generic_positions
from .gold_anchor import anchor_record
from .selection import CACHE_DIR as SELECTION_CACHE_DIR
from .selection import (
    MASK_COVERAGE_COPY_THRESHOLD,
    Selection,
    _positions,
    policy_info,
    reconstruct,
    uses_copy_gate,
)

CACHE_DIR = SELECTION_CACHE_DIR / "mask_coverage_kinds_v1"
KEY_SEP = "|"
SPAN = "span"
TOKEN = "token"
LEVELS = (SPAN, TOKEN)
# Per (kind, level): the gold units, those the selection covers entirely, and those it touches at all.
GOLD = "gold"
FULL = "full"
OVERLAP = "overlap"
STATS = (GOLD, FULL, OVERLAP)
STRICT_RECALL = "strict_recall"
RELAXED_RECALL = "relaxed_recall"
RECALL_BY_STRICTNESS = {"strict": STRICT_RECALL, "relaxed": RELAXED_RECALL}
VERIFIED = "verified"
ESTIMATED = "estimated"
UNAVAILABLE = "unavailable"
# The tracks the masking tables score (`replacement.full_population(include_estimated=True)`).
SCORED_TRACKS = (VERIFIED, ESTIMATED)
# A kind enters the figures and the LaTeX table with at least this many gold units pooled; the CSVs keep every kind.
MIN_GOLD = 500
# Words a gold label spells as an acronym; every other word of a label without a display name is lower-cased.
ACRONYMS = frozenset({"API", "CVV", "DOB", "HTTP", "IBAN", "ID", "IP", "IPV4", "IPV6", "MAC", "PIN", "SSN", "URL"})
LEVEL_TITLES = {SPAN: "Span recall (strict)", TOKEN: "Token recall (strict)"}

Counts = Counter[str]


def join_key(label: str, level: str, stat: str) -> str:
    return KEY_SEP.join((label, level, stat))


def split_key(key: str) -> tuple[str, str, str]:
    label, level, stat = key.rsplit(KEY_SEP, 2)
    return label, level, stat


def record_kind_counts(
    record: Mapping[str, object], benchmark: str, kinds: Collection[str] | None, evidence: Selection
) -> Counts:
    """Gold units per kind and level, and how many of them the selection covers entirely (`full`) or at all.

    Keys are `join_key(label, level, stat)`. Gold, ignored regions, generic words and the selected positions are
    those of `mask_coverage.record_counts`; a kind outside `kinds` is ignored there and is not reported here.
    """
    anchored, _ = anchor_record(record, benchmark)
    text = str(record["text"])
    gold: set[tuple[int, int]] = set()
    labelled: list[tuple[int, int, str]] = []
    ignored: list[tuple[int, int]] = []
    for span in anchored.get("spans", []):  # type: ignore[union-attr]
        interval = (int(span["start"]), int(span["end"]))
        if kinds is None or span["label"] in kinds:
            gold.add(interval)
            labelled.append((*interval, str(span["label"])))
        else:
            ignored.append(interval)
    ignored.extend((int(s["start"]), int(s["end"])) for s in anchored.get("ignore_spans", []))  # type: ignore[union-attr]
    tokens = lexical_tokens(text, record.get("language"))
    # As in `record_counts`: generic words inside gold are left out only under the `ignore` policy; empty under `count`.
    generic = scored_generic_positions(text, labelled, tokens)
    gold_positions = _positions(sorted(gold), len(text)) - generic
    ignore = (_positions(ignored, len(text)) | generic) - gold_positions
    content = {index for index, char in enumerate(text) if substantive(char)}
    selected = (_positions(evidence.intervals, len(text)) - ignore) & content
    intervals_by_label: defaultdict[str, set[tuple[int, int]]] = defaultdict(set)
    for start, end, label in labelled:
        intervals_by_label[label].add((start, end))
    counts: Counts = Counter()
    for label, intervals in intervals_by_label.items():
        spans = [unit for start, end in sorted(intervals) if (unit := (set(range(start, end)) & content) - generic)]
        token_units = {
            (frozenset(range(max(start, token_start), min(end, token_end))) & content) - generic
            for start, end in intervals
            for token_start, token_end in tokens
            if start < token_end and token_start < end
        }
        token_units.discard(frozenset())
        for level, units in ((SPAN, spans), (TOKEN, token_units)):
            counts[join_key(label, level, GOLD)] += len(units)
            counts[join_key(label, level, FULL)] += sum(unit <= selected for unit in units)
            counts[join_key(label, level, OVERLAP)] += sum(bool(unit & selected) for unit in units)
    return counts


@lru_cache(maxsize=1)
def _module_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def evaluate_file(
    path: Path,
    *,
    copy_threshold: float = MASK_COVERAGE_COPY_THRESHOLD,
    kinds: Collection[str] | None = None,
    cache_dir: Path = CACHE_DIR,
    force: bool = False,
) -> dict[str, object]:
    """Per-kind counts of one scrubbed benchmark file per evidence track, as the mask-coverage tables select it; cached.

    Evidence and tracks follow `selection.evaluate_file` under the mask-coverage policy: a record whose selection
    cannot be resolved (or whose gate is unreadable) is `unavailable` and scores nothing.
    """
    path = Path(path)
    _, scrubber = split_scrubbed_stem(path)
    benchmark = path.parent.name
    stat = path.stat()
    header = {
        **policy_info(),
        "module_sha256": _module_digest(),
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "kinds": sorted(kinds) if kinds is not None else None,
        "copy_threshold": copy_threshold if uses_copy_gate(scrubber) else None,
    }
    scope = json.dumps({key: header[key] for key in ("kinds", "copy_threshold")}, sort_keys=True)
    cache_path = cache_dir / f"{benchmark}.{scrubber}.{hashlib.sha256(scope.encode()).hexdigest()[:16]}.json"
    if not force and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("header") == header:
            return cached
    counts: defaultdict[str, Counts] = defaultdict(Counter)
    records: Counts = Counter()
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            try:
                evidence = reconstruct(record, scrubber, copy_threshold=copy_threshold, scoring_policy="mask_coverage")
                record_counts = record_kind_counts(record, benchmark, kinds, evidence)
            except ValueError:
                records[UNAVAILABLE] += 1
                continue
            track = VERIFIED if evidence.verified else ESTIMATED
            if evidence.evidence == UNAVAILABLE:
                track = UNAVAILABLE
            records[track] += 1
            if track != UNAVAILABLE:
                counts[track].update(record_counts)
    if (path.stat().st_size, path.stat().st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise RuntimeError(f"Input changed during evaluation: {path}")
    result = {
        "header": header,
        "benchmark": benchmark,
        "scrubber": scrubber,
        "records": dict(records),
        "counts": {track: dict(counter) for track, counter in counts.items()},
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(f".{uuid4().hex}.partial")
    temporary.write_text(json.dumps(result) + "\n", encoding="utf-8")
    temporary.replace(cache_path)
    return result


def _evaluate_job(job: tuple[Path, Collection[str] | None], *, copy_threshold: float, force: bool) -> dict[str, object]:
    path, kinds = job
    return evaluate_file(path, copy_threshold=copy_threshold, kinds=kinds, force=force)


def evaluate_many(
    paths: Iterable[Path],
    *,
    workers: int,
    copy_threshold: float = MASK_COVERAGE_COPY_THRESHOLD,
    kinds_by_scrubber: Mapping[str, Collection[str] | None] | None = None,
    force: bool = False,
) -> list[dict[str, object]]:
    """`evaluate_file` over `paths` in parallel, in their order; a scrubber's kinds come from `kinds_by_scrubber`."""
    jobs = [
        (Path(path), (kinds_by_scrubber or {}).get(split_scrubbed_stem(Path(path))[1]))
        for path in paths
    ]
    job = partial(_evaluate_job, copy_threshold=copy_threshold, force=force)
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs) or 1))) as pool:
        return list(pool.map(job, jobs))


def with_recall(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` with strict (`full / gold`) and relaxed (`overlap / gold`) recall; NaN without gold."""
    gold = frame[GOLD].where(frame[GOLD] > 0)
    return frame.assign(**{STRICT_RECALL: frame[FULL] / gold, RELAXED_RECALL: frame[OVERLAP] / gold})


def kind_frame(results: Iterable[Mapping[str, object]], *, tracks: Sequence[str] = SCORED_TRACKS) -> pd.DataFrame:
    """One row per (benchmark, scrubber, label, level): gold, full and overlap counts over `tracks`, and both recalls."""
    totals: defaultdict[tuple[str, str, str, str], Counts] = defaultdict(Counter)
    for result in results:
        for track in tracks:
            for key, count in result["counts"].get(track, {}).items():  # type: ignore[union-attr]
                label, level, stat = split_key(key)
                totals[(str(result["benchmark"]), str(result["scrubber"]), label, level)][stat] += count
    frame = pd.DataFrame(
        [
            {"benchmark": benchmark, "scrubber": scrubber, "label": label, "level": level,
             **{stat: counts[stat] for stat in STATS}}
            for (benchmark, scrubber, label, level), counts in totals.items()
        ],
        columns=["benchmark", "scrubber", "label", "level", *STATS],
    )
    return with_recall(frame)


def pooled_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Counts summed over the benchmarks per (scrubber, label, level), recalls recomputed from the sums (micro).

    Every scrubber must cover the same benchmarks, or the pooled rows would weigh different data.
    """
    benchmarks_by_scrubber = frame.groupby("scrubber")["benchmark"].agg(frozenset)
    if benchmarks_by_scrubber.nunique() > 1:
        raise ValueError(f"Scrubbers cover different benchmarks: {benchmarks_by_scrubber.to_dict()}")
    pooled = frame.groupby(["scrubber", "label", "level"], as_index=False)[list(STATS)].sum()
    return with_recall(pooled)


def recall_table(
    pooled: pd.DataFrame,
    systems: Sequence[str],
    *,
    level: str = SPAN,
    strictness: str = "strict",
    min_gold: int = MIN_GOLD,
) -> pd.DataFrame:
    """Kinds as rows, most gold first and at least `min_gold` gold units, one recall column per system after `gold`.

    `gold` is the largest denominator among the systems, which is every system's under one shared kind scope.
    """
    subset = pooled[pooled.level.eq(level) & pooled.scrubber.isin(systems)]
    table = subset.pivot(index="label", columns="scrubber", values=RECALL_BY_STRICTNESS[strictness])
    table = table.reindex(columns=list(systems))
    table.insert(0, GOLD, subset.groupby("label")[GOLD].max())
    table = table[table[GOLD] >= min_gold].sort_values(GOLD, ascending=False)
    table.columns.name = None
    return table


def delta_table(table: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Every system's recall minus `reference`'s, per kind; `gold` kept, the reference itself dropped."""
    systems = [column for column in table.columns if column not in (GOLD, reference)]
    return table[[GOLD]].join(table[systems].sub(table[reference], axis=0))


def kind_display_name(label: str, kind_names: Mapping[str, str] | None = None) -> str:
    """`kind_names[label]`, else the label in words: `GENERIC_ID` -> `Generic ID`, `HTTP_COOKIE` -> `HTTP cookie`."""
    if kind_names and label in kind_names:
        return kind_names[label]
    words = [word if word in ACRONYMS else word.lower() for word in label.split("_")]
    return " ".join([words[0][:1].upper() + words[0][1:], *words[1:]]) if words else label


def latex_recall_table(
    tables: Mapping[str, pd.DataFrame],
    systems: Sequence[str],
    *,
    names: Mapping[str, str],
    caption: str,
    label: str,
    kind_names: Mapping[str, str] | None = None,
) -> str:
    """A `booktabs` float: kinds as rows (with the gold span count), one column group per level, best recall bold."""
    first = next(iter(tables.values()))
    order = list(first.index)
    index = pd.Index([kind_display_name(kind, kind_names) for kind in order], name="Kind")
    gold = pd.DataFrame({("", "Gold spans"): [f"{first.at[kind, GOLD]:,.0f}" for kind in order]}, index=index)
    groups = [
        format_cells(table.reindex(order)[list(systems)].set_axis(index), best=BEST_MAX, along=BY_ROW)
        .set_axis(pd.MultiIndex.from_product([[LEVEL_TITLES.get(level, level)], [names[s] for s in systems]]), axis=1)
        for level, table in tables.items()
    ]
    return latex_table(
        pd.concat([gold, *groups], axis=1), caption=caption, label=label, escape_cells=False, style=PAPER_STYLE
    )
