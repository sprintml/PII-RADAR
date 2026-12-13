"""Every replaced gold span of a rewriter's benchmark output, with the document context its checks need.

The span eval (`eval.SpanAccumulator` -> `radar.RadarAccumulator`) pools what stands in each replaced span into one
counter per file, which is all the shape rule needs. The structural checks and the profile comparison need more than
the string: a national-format phone number is valid only in a country, and a PII-RADAR surrogate is judged against the
profile its own document was conditioned on. So one pass over a scrubbed file -- the eval's own pass, so the outcomes
and surrogates are the eval's -- keeps every `placeholder` / `regenerated` span as a row with its document's language,
stated region and locale and, for PII-RADAR, the regions of the profiles it was conditioned on (`IDENTITY`); the profiles
themselves go to a second frame, one row per document. `gold_frame` gives the benchmarks' own values the same context,
read from the exported documents like `variety.gold_counters`.

Tables are cached as parquet under `CACHE_DIR`, the header (table version, `EVAL_VERSION`, data universe, the source
file's stamp) in the schema metadata; `agreement` checks the span rows against the eval caches' counters.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..common.env import DATA_UNIVERSE
from ..common.jsonl import read_jsonl
from ..common.paths import BENCHMARK_EVAL_DIR, BENCHMARKS_DIR, split_scrubbed_stem
from ..common.scrubber_names import is_rewrite_scrubber
from ..random_split.leak_metrics import ScrubbedFileAccumulator
from .eval import EVAL_VERSION, PARTIAL_SUFFIX, SpanAccumulator, source_stamp
from .gold_anchor import anchor_record, anchor_record_spans
from .radar import PLACEHOLDER, REGENERATED
from .registry import DOCUMENTS_FILENAME, classify_benchmark_dir

# Bump when a column or the row rule changes; every cached table is then rebuilt.
TABLE_VERSION: Final = 2
CACHE_DIR: Final = BENCHMARK_EVAL_DIR / "replaced_spans"
SPANS_SUFFIX: Final = ".spans.parquet"
PROFILES_SUFFIX: Final = ".profiles.parquet"
GOLD_SUFFIX: Final = ".gold.parquet"
HEADER_KEY: Final = b"replaced_spans"

# Same value as `pii_detect.radar.PROFILES_COLUMN`; that module imports torch, which the pool workers must not load.
PROFILES_COLUMN: Final = "radar_profiles"
# `key:value; key:value` (PII-RADAR's `plain-key-value-v1`, `src/radar/data/profiles/serialization.py`: field
# separator "; ", pair separator ":"); a value never
# holds the field separator, but may hold a colon (an IPv6 address), so each field splits at its first colon only.
PROFILE_FIELD_SEPARATOR: Final = "; "
PROFILE_PAIR_SEPARATOR: Final = ":"
# What a several-profile prefix joins its profiles with (`src.radar.data.profiles.serialization.PROFILE_PREFIX_SEPARATOR`).
PROFILE_PREFIX_SEPARATOR: Final = "\n"
PROFILE_REGION_FIELD: Final = "region"
IDENTITY_SEPARATOR: Final = "|"

# The outcomes that put a replacement in the gold span's place.
REPLACED_OUTCOMES: Final = frozenset({PLACEHOLDER, REGENERATED})

BENCHMARK: Final = "benchmark"
SCRUBBER: Final = "scrubber"
SAMPLE_ID: Final = "sample_id"
RECORD_ID: Final = "record_id"  # Zero-based source row; sample_id can repeat across variants.
LANGUAGE: Final = "language"
REGION: Final = "region"
LOCALE: Final = "locale"
IDENTITY: Final = "identity"
LABEL: Final = "label"
GOLD: Final = "gold"
OUTCOME: Final = "outcome"
SURROGATE: Final = "surrogate"
VALUE: Final = "value"
PROFILES: Final = "profiles"
CONTEXT_COLUMNS: Final = (LANGUAGE, REGION, LOCALE)
SPAN_COLUMNS: Final = (BENCHMARK, SCRUBBER, SAMPLE_ID, RECORD_ID, *CONTEXT_COLUMNS, IDENTITY, LABEL, GOLD, OUTCOME, SURROGATE)
PROFILE_COLUMNS: Final = (BENCHMARK, SCRUBBER, SAMPLE_ID, RECORD_ID, PROFILES)
GOLD_COLUMNS: Final = (BENCHMARK, SAMPLE_ID, *CONTEXT_COLUMNS, LABEL, VALUE)
META_KEY: Final = "meta"


@dataclass(frozen=True)
class Replaced:
    """The replaced spans of one or more files, and the profiles of their documents (PII-RADAR only; else no rows)."""

    spans: pd.DataFrame
    profiles: pd.DataFrame


# --- Profiles ----------------------------------------------------------------------------------------------


def parse_profile(text: str) -> dict[str, str]:
    """The fields of one rendered profile; a repeated key keeps its first value."""
    fields: dict[str, str] = {}
    for part in str(text).split(PROFILE_FIELD_SEPARATOR):
        key, separator, value = part.partition(PROFILE_PAIR_SEPARATOR)
        key, value = key.strip(), value.strip()
        if separator and key and value:
            fields.setdefault(key, value)
    return fields


def profiles_of(raw: object) -> list[dict[str, str]]:
    """The profiles of one document's profile column (a JSON list of rendered prefixes, one per piece).

    A prefix of a several-profile export (`PII-RADAR-multiperson`, `config.prefix_profiles` > 1) holds one profile per
    line, so every line is a profile of its own, in piece order then line order.
    """
    if raw is None or raw == "":
        return []
    try:
        texts = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return []
    if not isinstance(texts, list):
        return []
    return [parse_profile(line) for text in texts if text for line in str(text).split(PROFILE_PREFIX_SEPARATOR) if line]


def identity_regions(profiles: Sequence[Mapping[str, str]]) -> tuple[str, ...]:
    """The regions the profiles state, each once, in piece order."""
    return tuple(dict.fromkeys(p[PROFILE_REGION_FIELD] for p in profiles if p.get(PROFILE_REGION_FIELD)))


def split_identity(identity: object) -> tuple[str, ...]:
    """`IDENTITY` cell -> the regions it joins (`()` for a document without profiles)."""
    return tuple(code for code in str(identity or "").split(IDENTITY_SEPARATOR) if code)


# --- One pass --------------------------------------------------------------------------------------------


def _record_context(record: Mapping[str, object]) -> dict[str, object]:
    meta = record.get(META_KEY)
    meta = meta if isinstance(meta, Mapping) else {}
    return {
        LANGUAGE: record.get(LANGUAGE) or None,
        REGION: meta.get(REGION) or None,
        LOCALE: meta.get(LOCALE) or None,
    }


def _sample_id(record: Mapping[str, object], position: int) -> str:
    """The id `eval.SpanAccumulator.add` gives the record (its count of records so far as the last resort)."""
    return str(record.get(SAMPLE_ID) or record.get("user_id") or position)


def _benchmark_and_scrubber(path: Path) -> tuple[str, str]:
    benchmark = path.parent.name
    if classify_benchmark_dir(benchmark) is None:
        raise ValueError(f"{path} is not under a benchmark directory")
    _, scrubber = split_scrubbed_stem(path)
    if not is_rewrite_scrubber(scrubber):
        raise ValueError(f"{scrubber} is not a rewriter: its output replaces nothing")
    return benchmark, scrubber


def collect(path: Path) -> Replaced:
    """The replaced spans and the document profiles of one scrubbed benchmark file, in one eval-identical pass."""
    path = Path(path)
    benchmark, scrubber = _benchmark_and_scrubber(path)
    rows: list[dict[str, object]] = []
    profile_rows: list[dict[str, object]] = []
    context: dict[str, object] = {}

    def surrogate_sink(sample_id: str, label: str, value: str, outcome: str, surrogate: str, distance: float) -> None:
        if outcome in REPLACED_OUTCOMES:
            rows.append(
                {**context, SAMPLE_ID: sample_id, LABEL: label, GOLD: value, OUTCOME: outcome, SURROGATE: surrogate}
            )

    record_accumulator = ScrubbedFileAccumulator(path, max_examples=0)
    span_accumulator = SpanAccumulator(benchmark, scrubber=scrubber, max_examples=0, surrogate_sink=surrogate_sink)
    for record_id, record in enumerate(read_jsonl(path)):
        anchored, _changes = anchor_record(record, benchmark)
        view = record_accumulator.add(anchored)
        if view is None:
            continue
        sample_id = _sample_id(view.record, span_accumulator.records)
        profiles = profiles_of(record.get(PROFILES_COLUMN))
        context = {
            BENCHMARK: benchmark,
            SCRUBBER: scrubber,
            RECORD_ID: record_id,
            **_record_context(record),
            IDENTITY: IDENTITY_SEPARATOR.join(identity_regions(profiles)),
        }
        span_accumulator.add(view)
        if PROFILES_COLUMN in record:
            profile_rows.append(
                {BENCHMARK: benchmark, SCRUBBER: scrubber, SAMPLE_ID: sample_id, RECORD_ID: record_id, PROFILES: record[PROFILES_COLUMN]}
            )
    return Replaced(
        spans=pd.DataFrame(rows, columns=list(SPAN_COLUMNS)),
        profiles=pd.DataFrame(profile_rows, columns=list(PROFILE_COLUMNS)),
    )


def gold_frame(benchmark: str, *, benchmarks_dir: Path = BENCHMARKS_DIR) -> pd.DataFrame:
    """Every gold span of a benchmark's exported documents, re-anchored like the eval, with its document context."""
    rows = [
        {
            BENCHMARK: benchmark,
            SAMPLE_ID: _sample_id(record, position),
            **_record_context(record),
            LABEL: str(span[LABEL]),
            VALUE: str(span[VALUE]),
        }
        for position, record in enumerate(read_jsonl(Path(benchmarks_dir) / benchmark / DOCUMENTS_FILENAME))
        for span in anchor_record_spans(record, benchmark).get("spans") or ()
    ]
    return pd.DataFrame(rows, columns=list(GOLD_COLUMNS))


# --- Cache -----------------------------------------------------------------------------------------------


def _header(source: Path) -> dict[str, object]:
    return {
        "table_version": TABLE_VERSION,
        "eval_version": EVAL_VERSION,
        "data_universe": DATA_UNIVERSE,
        "source": source_stamp(source),
    }


def cache_paths(scrubbed_path: Path, cache_dir: Path = CACHE_DIR) -> tuple[Path, Path]:
    """`(spans, profiles)` cache files of one scrubbed benchmark file."""
    benchmark, scrubber = _benchmark_and_scrubber(Path(scrubbed_path))
    stem = f"{benchmark}.{scrubber}"
    return cache_dir / f"{stem}{SPANS_SUFFIX}", cache_dir / f"{stem}{PROFILES_SUFFIX}"


def gold_cache_path(benchmark: str, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / f"{benchmark}{GOLD_SUFFIX}"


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


def is_cached(scrubbed_path: Path, *, cache_dir: Path = CACHE_DIR) -> bool:
    """Whether both tables of the file are on disk and were built from its current bytes under the current rules."""
    header = _header(Path(scrubbed_path))
    return all(_cached_header(target) == header for target in cache_paths(scrubbed_path, cache_dir))


def collect_and_write(scrubbed_path: Path, *, cache_dir: Path = CACHE_DIR) -> None:
    """`collect` one file into its cache tables (the process-pool job: nothing large travels back)."""
    scrubbed_path = Path(scrubbed_path)
    replaced = collect(scrubbed_path)
    header = _header(scrubbed_path)
    spans_path, profiles_path = cache_paths(scrubbed_path, cache_dir)
    _write(replaced.spans, spans_path, header)
    _write(replaced.profiles, profiles_path, header)


def _read(target: Path, columns: Sequence[str]) -> pd.DataFrame:
    return pd.read_parquet(target).reindex(columns=list(columns))


def load_many(
    scrubbed_paths: Iterable[Path], *, workers: int, cache_dir: Path = CACHE_DIR, force: bool = False
) -> Replaced:
    """The tables of every file, concatenated; stale or missing ones are built first on a process pool."""
    paths = [Path(path) for path in scrubbed_paths]
    stale = [path for path in paths if force or not is_cached(path, cache_dir=cache_dir)]
    if stale:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(stale)))) as pool:
            list(pool.map(partial(collect_and_write, cache_dir=cache_dir), stale))
    spans, profiles = [], []
    for path in paths:
        spans_path, profiles_path = cache_paths(path, cache_dir)
        spans.append(_read(spans_path, SPAN_COLUMNS))
        profiles.append(_read(profiles_path, PROFILE_COLUMNS))
    return Replaced(
        spans=pd.concat(spans, ignore_index=True) if spans else pd.DataFrame(columns=list(SPAN_COLUMNS)),
        profiles=pd.concat(profiles, ignore_index=True) if profiles else pd.DataFrame(columns=list(PROFILE_COLUMNS)),
    )


def load_gold(
    benchmarks: Iterable[str],
    *,
    benchmarks_dir: Path = BENCHMARKS_DIR,
    cache_dir: Path = CACHE_DIR,
    force: bool = False,
) -> pd.DataFrame:
    """`gold_frame` of every benchmark, cached per benchmark on its exported documents' stamp."""
    frames = []
    for benchmark in benchmarks:
        target = gold_cache_path(benchmark, cache_dir)
        header = _header(Path(benchmarks_dir) / benchmark / DOCUMENTS_FILENAME)
        if force or _cached_header(target) != header:
            _write(gold_frame(benchmark, benchmarks_dir=benchmarks_dir), target, header)
        frames.append(_read(target, GOLD_COLUMNS))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(GOLD_COLUMNS))


# --- Agreement with the eval caches ------------------------------------------------------------------------------


AGREEMENT_KEY: Final = (BENCHMARK, SCRUBBER, LABEL, OUTCOME, SURROGATE)
TABLE_SPANS: Final = "table_spans"
CACHE_SPANS: Final = "cache_spans"


def agreement(spans: pd.DataFrame, results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """The (benchmark, scrubber, label, outcome, surrogate) cells whose span count differs between the table and the
    `radar.surrogates` counters of the eval caches; no rows when the two agree."""
    cached: Counter[tuple[str, ...]] = Counter()
    for result in results:
        radar = result["span_eval"].get("radar") or {}  # type: ignore[union-attr]
        for key, count in (radar.get("surrogates") or {}).items():
            label, outcome, surrogate = key.split("|", 2)
            cached[(str(result[BENCHMARK]), str(result[SCRUBBER]), label, outcome, surrogate)] += int(count)
    table = Counter(
        {key: int(count) for key, count in spans.groupby(list(AGREEMENT_KEY), dropna=False).size().items()}
    )
    rows = [
        {**dict(zip(AGREEMENT_KEY, key)), TABLE_SPANS: table.get(key, 0), CACHE_SPANS: cached.get(key, 0)}
        for key in set(table) | set(cached)
        if table.get(key, 0) != cached.get(key, 0)
    ]
    return pd.DataFrame(rows, columns=[*AGREEMENT_KEY, TABLE_SPANS, CACHE_SPANS])
