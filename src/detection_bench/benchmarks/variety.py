"""The rewrite scrubbers' surrogates and the benchmarks' own values, counted per gold kind.

Reads the `radar.surrogates` counter of the span eval (EVAL_VERSION 4): `pooled_counters` gives the surrogates per
(scrubber, kind) pooled over the benchmarks, `gold_counters` / `gold_counters_or_load` the benchmark's own values,
the reference that `value_ranks` ranks the surrogate pools against.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..common.env import DATA_UNIVERSE
from ..common.jsonl import read_jsonl
from ..common.paths import BENCHMARK_EVAL_DIR, BENCHMARKS_DIR
from .eval import EVAL_VERSION, source_stamp
from .gold_anchor import anchor_record_spans
from .radar import SURROGATE_OUTCOMES
from .registry import DOCUMENTS_FILENAME

# The `scrubber` value of the reference rows built from the benchmarks' own gold values.
GOLD = "gold"
# The anchored gold counters of one benchmark, cached next to the eval caches under the same version / stamp rule.
GOLD_COUNTERS_SUFFIX = ".gold_counters.json"
GOLD_COUNTERS_KEY = "counters"
PARTIAL_SUFFIX = ".partial"


def surrogate_counters(
    radar: Mapping[str, object], outcomes: Sequence[str] = SURROGATE_OUTCOMES
) -> dict[str, Counter[str]]:
    """Per gold label, `Counter(surrogate -> spans)` over the given outcomes."""
    counters: dict[str, Counter[str]] = defaultdict(Counter)
    wanted = set(outcomes)
    for key, count in radar["surrogates"].items():  # type: ignore[union-attr]
        label, outcome, surrogate = key.split("|", 2)
        if outcome in wanted:
            counters[label][surrogate] += count
    return dict(counters)


def pooled_counters(
    results: Iterable[Mapping[str, object]], outcomes: Sequence[str] = SURROGATE_OUTCOMES
) -> dict[tuple[str, str], Counter[str]]:
    """The surrogates per (scrubber, label), summed over benchmarks (documents never overlap)."""
    pooled: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for result in results:
        radar = result["span_eval"].get("radar")  # type: ignore[union-attr]
        if not radar:
            continue
        for label, counter in surrogate_counters(radar, outcomes).items():
            pooled[(str(result["scrubber"]), label)].update(counter)
    return dict(pooled)


# --- The benchmark's own values, as the reference -------------------------------------------------------


@dataclass(frozen=True)
class GoldCounters:
    """Per gold label: `values` = `Counter(value -> spans)`, `docs` = `Counter(value -> documents it occurs in)`."""

    values: dict[str, Counter[str]]
    docs: dict[str, Counter[str]]


def gold_counters(benchmark: str, *, benchmarks_dir: Path = BENCHMARKS_DIR) -> GoldCounters:
    """Span and document counts of every gold value, one pass over the benchmark's exported documents."""
    values: dict[str, Counter[str]] = defaultdict(Counter)
    docs: dict[str, Counter[str]] = defaultdict(Counter)
    for record in read_jsonl(benchmarks_dir / benchmark / DOCUMENTS_FILENAME):
        seen: set[tuple[str, str]] = set()
        for span in anchor_record_spans(record, benchmark).get("spans") or ():
            label, value = str(span["label"]), str(span["value"])
            values[label][value] += 1
            seen.add((label, value))
        for label, value in seen:
            docs[label][value] += 1
    return GoldCounters(values=dict(values), docs=dict(docs))


def gold_counters_cache_path(benchmark: str, cache_dir: Path = BENCHMARK_EVAL_DIR) -> Path:
    return cache_dir / f"{benchmark}{GOLD_COUNTERS_SUFFIX}"


def gold_counters_or_load(
    benchmark: str,
    *,
    benchmarks_dir: Path = BENCHMARKS_DIR,
    cache_dir: Path = BENCHMARK_EVAL_DIR,
    force: bool = False,
) -> GoldCounters:
    """`gold_counters`, cached as `<cache_dir>/<benchmark>.gold_counters.json`.

    The pass over the exported documents re-anchors every gold span, and on the 100k-document benchmarks it took the
    notebook the better part of a minute per run for numbers that only change with the export or the anchoring
    rules; so the cache is keyed like the eval caches, on the documents' source stamp and `EVAL_VERSION` (whose ledger
    records every change of the gold-shaping rules), plus the data universe.
    """
    documents = Path(benchmarks_dir) / benchmark / DOCUMENTS_FILENAME
    stamp = source_stamp(documents)
    cache_path = gold_counters_cache_path(benchmark, cache_dir)
    if not force and cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            payload.get("eval_version") == EVAL_VERSION
            and payload.get("data_universe") == DATA_UNIVERSE
            and payload.get("source") == stamp
        ):
            counters = payload[GOLD_COUNTERS_KEY]
            return GoldCounters(
                values={label: Counter(values) for label, values in counters["values"].items()},
                docs={label: Counter(values) for label, values in counters["docs"].items()},
            )
    counters = gold_counters(benchmark, benchmarks_dir=benchmarks_dir)
    payload = {
        "eval_version": EVAL_VERSION,
        "data_universe": DATA_UNIVERSE,
        "source": stamp,
        GOLD_COUNTERS_KEY: {"values": counters.values, "docs": counters.docs},
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial = cache_path.with_name(cache_path.name + PARTIAL_SUFFIX)
    partial.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(partial, cache_path)
    return counters
