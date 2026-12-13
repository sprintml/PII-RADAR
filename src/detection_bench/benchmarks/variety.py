"""How varied the rewrite scrubbers' surrogates are: distinct values, concentration, reuse and template fills.

Reads the `radar` sub-result of the span eval (`surrogates`, `surrogate_docs`, `relations`, `ledger_replacements`,
EVAL_VERSION 4) and answers, per scrubber and gold kind: how many distinct surrogates stand behind the spans, how
much of the mass the few most frequent ones carry, how often one surrogate serves several documents, whether the
surrogate is a template fill of the original (same character shape, a shared word) and whether it matches a
generic fingerprint (`example.com`, a 555 phone). `gold_counters` / `pooled_gold_variety_frame` give the benchmark's
own values the same statistics, as the reference for "as varied as the data it rewrites". The notebook shows the
distinct ratio, top-10 share, multi-document share and placeholder share per kind (Gold on the two comparable
ones) plus the most-frequent-surrogates table; the rest is module-only.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from ..common.env import DATA_UNIVERSE
from ..common.jsonl import read_jsonl
from ..common.paths import BENCHMARK_EVAL_DIR, BENCHMARKS_DIR
from ..common.scrubber_names import (
    base_scrubber,
    is_rewrite_scrubber,
    presidio_threshold,
)
from .eval import EVAL_VERSION, FRAME_KEY_COLS, KEY_COLUMNS, source_stamp, split_key
from .gold_anchor import anchor_record_spans
from .radar import PLACEHOLDER, REGENERATED, RELATIONS, SURROGATE_OUTCOMES
from .registry import DOCUMENTS_FILENAME

TOP_K = 10
# The `scrubber` value of the reference rows built from the benchmarks' own gold values.
GOLD = "gold"
# The anchored gold counters of one benchmark, cached next to the eval caches under the same version / stamp rule.
GOLD_COUNTERS_SUFFIX = ".gold_counters.json"
GOLD_COUNTERS_KEY = "counters"
PARTIAL_SUFFIX = ".partial"
EMAIL_DOMAIN_RE = re.compile(r"@([\w.-]+)\s*$")
# Generic fingerprints per kind: values a model falls back on when it does not invent one. A stated convention,
# separate from `shapes.PLACEHOLDER_RE` (which marks stand-in tokens, not stock values).
GENERIC_RE_BY_KIND: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        "EMAIL": re.compile(r"@(?:example|email|domain|test|sample|mail|company|anonymous)\.(?:com|org|net)\s*$", re.IGNORECASE),
        "PHONE": re.compile(r"(?<!\d)555(?!\d)|(\d)\1{6,}|1234567|0000000"),
        "URL": re.compile(r"(?:example|website|domain|test)\.(?:com|org|net)", re.IGNORECASE),
        "PERSON_NAME": re.compile(r"\b(?:john|jane)\s+(?:doe|smith)\b", re.IGNORECASE),
        "ADDRESS": re.compile(r"\b(?:main|elm|oak|maple)\s+(?:st|street|road|rd|ave|avenue)\b|anytown", re.IGNORECASE),
        "STREET": re.compile(r"\b(?:main|elm|oak|maple)\s+(?:st|street|road|rd|ave|avenue)\b", re.IGNORECASE),
        "CITY": re.compile(r"\banytown\b|\bsomewhere\b|\bcityville\b", re.IGNORECASE),
    }
)

VARIETY_COLUMNS = (
    "n",
    "distinct",
    "distinct_ratio",
    "top1_share",
    "top10_share",
    "effective_values",
    "normalized_entropy",
    "repeat_share",
    "multi_doc_share",
    "placeholder_share",
    "top1",
)
CROSS_PERSON_COLUMNS = ("n", "gold_hits", "cross_person_share", "distinct_n", "distinct_hits", "distinct_hit_share")


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


def _keys(result: Mapping[str, object]) -> dict[str, object]:
    scrubber = str(result["scrubber"])
    return {
        **{col: result[col] for col in FRAME_KEY_COLS},
        "base_scrubber": base_scrubber(scrubber),
        "threshold": presidio_threshold(scrubber),
        "rewrite": is_rewrite_scrubber(scrubber),
    }


def _radar_of(result: Mapping[str, object]) -> Mapping[str, object] | None:
    return result["span_eval"].get("radar")  # type: ignore[union-attr,return-value]


# --- Counters -----------------------------------------------------------------------------------------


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


def surrogate_doc_counts(radar: Mapping[str, object]) -> dict[str, Counter[str]]:
    """Per gold label, `Counter(surrogate -> documents it occurs in)`."""
    docs: dict[str, Counter[str]] = defaultdict(Counter)
    for key, count in radar["surrogate_docs"].items():  # type: ignore[union-attr]
        label, surrogate = key.split("|", 1)
        docs[label][surrogate] += count
    return dict(docs)


def variety_stats(counter: Counter[str], doc_counts: Mapping[str, int] | None = None) -> dict[str, float | str]:
    """Concentration statistics of one value distribution.

    `distinct_ratio` = distinct / n (1.0 = every span got its own surrogate); `topK_share` = mass of the K most
    frequent values; `effective_values` = exp(entropy), the number of equally likely values that would give the
    same entropy; `normalized_entropy` = entropy / log(distinct) (1.0 = uniform over the distinct values, 0 when
    there is one); `repeat_share` = spans whose surrogate occurs more than once; `multi_doc_share` = spans whose
    surrogate is used in at least two documents (needs `doc_counts`).
    """
    n = sum(counter.values())
    if n == 0:
        return {column: math.nan for column in VARIETY_COLUMNS} | {"n": 0, "distinct": 0, "top1": ""}
    ranked = counter.most_common()
    distinct = len(ranked)
    entropy = -sum(count / n * math.log(count / n) for _, count in ranked)
    repeated = sum(count for _, count in ranked if count > 1)
    multi_doc = (
        sum(count for value, count in ranked if doc_counts.get(value, 0) >= 2) if doc_counts is not None else math.nan
    )
    return {
        "n": n,
        "distinct": distinct,
        "distinct_ratio": distinct / n,
        "top1_share": ranked[0][1] / n,
        "top10_share": sum(count for _, count in ranked[:TOP_K]) / n,
        "effective_values": math.exp(entropy),
        "normalized_entropy": entropy / math.log(distinct) if distinct > 1 else 0.0,
        "repeat_share": repeated / n,
        "multi_doc_share": _ratio(multi_doc, n) if doc_counts is not None else math.nan,
        "placeholder_share": math.nan,
        "top1": ranked[0][0],
    }


def _placeholder_totals(radar: Mapping[str, object]) -> Counter[str]:
    """Per gold label, spans whose surrogate is a placeholder token (`shapes.is_placeholder`)."""
    return Counter({label: sum(c.values()) for label, c in surrogate_counters(radar, (PLACEHOLDER,)).items()})


def _with_placeholder_share(stats: dict[str, float | str], placeholders: int) -> dict[str, float | str]:
    """`stats` with `placeholder_share` = placeholder spans / n (NaN when there are no spans)."""
    n = stats["n"]
    return {**stats, "placeholder_share": _ratio(placeholders, n) if isinstance(n, int) and n else math.nan}


# --- Frames ------------------------------------------------------------------------------------------


def variety_frame(results: Iterable[Mapping[str, object]], outcomes: Sequence[str] = SURROGATE_OUTCOMES) -> pd.DataFrame:
    """One row per (file, gold label): variety statistics of the surrogates placed in that label's spans."""
    rows = []
    for result in results:
        radar = _radar_of(result)
        if not radar:
            continue
        docs = surrogate_doc_counts(radar)
        placeholders = _placeholder_totals(radar)
        for label, counter in surrogate_counters(radar, outcomes).items():
            stats = _with_placeholder_share(variety_stats(counter, docs.get(label)), placeholders.get(label, 0))
            rows.append({**_keys(result), "label": label, **stats})
    return pd.DataFrame(rows, columns=[*KEY_COLUMNS, "label", *VARIETY_COLUMNS])


def pooled_counters(
    results: Iterable[Mapping[str, object]], outcomes: Sequence[str] = SURROGATE_OUTCOMES
) -> tuple[dict[tuple[str, str], Counter[str]], dict[tuple[str, str], Counter[str]]]:
    """`(surrogates, documents)` per (scrubber, label), summed over benchmarks (documents never overlap)."""
    pooled: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    pooled_docs: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for result in results:
        radar = _radar_of(result)
        if not radar:
            continue
        scrubber = str(result["scrubber"])
        for label, counter in surrogate_counters(radar, outcomes).items():
            pooled[(scrubber, label)].update(counter)
        for label, docs in surrogate_doc_counts(radar).items():
            pooled_docs[(scrubber, label)].update(docs)
    return dict(pooled), dict(pooled_docs)


def pooled_placeholder_totals(results: Iterable[Mapping[str, object]]) -> Counter[tuple[str, str]]:
    """Placeholder spans per (scrubber, label), summed over benchmarks."""
    totals: Counter[tuple[str, str]] = Counter()
    for result in results:
        radar = _radar_of(result)
        if not radar:
            continue
        for label, count in _placeholder_totals(radar).items():
            totals[(str(result["scrubber"]), label)] += count
    return totals


def pooled_variety_frame(
    results: Iterable[Mapping[str, object]], outcomes: Sequence[str] = SURROGATE_OUTCOMES
) -> pd.DataFrame:
    """One row per (scrubber, gold label), surrogates pooled over benchmarks."""
    results = list(results)
    pooled, pooled_docs = pooled_counters(results, outcomes)
    placeholders = pooled_placeholder_totals(results)
    rows = [
        {
            "scrubber": scrubber,
            "label": label,
            **_with_placeholder_share(variety_stats(counter, pooled_docs.get(key)), placeholders.get(key, 0)),
        }
        for key, counter in pooled.items()
        for scrubber, label in [key]
    ]
    return pd.DataFrame(rows, columns=["scrubber", "label", *VARIETY_COLUMNS])


def top_surrogates_frame(
    results: Iterable[Mapping[str, object]], *, top: int = TOP_K, outcomes: Sequence[str] = SURROGATE_OUTCOMES
) -> pd.DataFrame:
    """The `top` most frequent surrogates per (scrubber, label), pooled: rank, value, spans, share, documents."""
    pooled, pooled_docs = pooled_counters(results, outcomes)
    rows = []
    for (scrubber, label), counter in pooled.items():
        n = sum(counter.values())
        docs = pooled_docs.get((scrubber, label), Counter())
        for rank, (surrogate, count) in enumerate(counter.most_common(top), start=1):
            rows.append(
                {
                    "scrubber": scrubber,
                    "label": label,
                    "rank": rank,
                    "surrogate": surrogate,
                    "spans": count,
                    "share": count / n,
                    "documents": docs.get(surrogate, 0),
                }
            )
    return pd.DataFrame(rows, columns=["scrubber", "label", "rank", "surrogate", "spans", "share", "documents"])


def relation_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Per (file, label): regenerated spans and the share whose surrogate keeps the shape / shares a word."""
    rows = []
    for result in results:
        radar = _radar_of(result)
        if not radar:
            continue
        regenerated: Counter[str] = Counter()
        for key, count in radar["outcomes"].items():  # type: ignore[union-attr]
            label, outcome = split_key(key)
            if outcome == REGENERATED:
                regenerated[label] += count
        relations: dict[str, Counter[str]] = defaultdict(Counter)
        for key, count in radar["relations"].items():  # type: ignore[union-attr]
            label, relation = split_key(key)
            relations[label][relation] += count
        for label, n in regenerated.items():
            rows.append(
                {
                    **_keys(result),
                    "label": label,
                    "regenerated": n,
                    **{relation: relations[label].get(relation, 0) for relation in RELATIONS},
                    **{f"{relation}_share": _ratio(relations[label].get(relation, 0), n) for relation in RELATIONS},
                }
            )
    return pd.DataFrame(
        rows,
        columns=[*KEY_COLUMNS, "label", "regenerated", *RELATIONS,
                 *(f"{relation}_share" for relation in RELATIONS)],
    )


def generic_share(counter: Counter[str], label: str) -> float:
    """Share of spans whose surrogate matches the kind's generic fingerprint; NaN for kinds without one."""
    pattern = GENERIC_RE_BY_KIND.get(label)
    if pattern is None:
        return math.nan
    n = sum(counter.values())
    return _ratio(sum(count for value, count in counter.items() if pattern.search(value)), n)


def generic_frame(results: Iterable[Mapping[str, object]], outcomes: Sequence[str] = SURROGATE_OUTCOMES) -> pd.DataFrame:
    """Per (scrubber, label) with a fingerprint, pooled: the share of surrogates that are generic.

    Placeholders are included by default: `anonuser123@example.com` is both a placeholder and a stock domain, and
    the regenerated-only view would report zero generic e-mails for a model that puts everything on example.com.
    """
    pooled, _ = pooled_counters(results, outcomes)
    rows = [
        {"scrubber": scrubber, "label": label, "n": sum(counter.values()), "generic_share": generic_share(counter, label)}
        for (scrubber, label), counter in pooled.items()
        if label in GENERIC_RE_BY_KIND
    ]
    return pd.DataFrame(rows, columns=["scrubber", "label", "n", "generic_share"])


def email_domain_frame(
    results: Iterable[Mapping[str, object]], *, top: int = TOP_K, outcomes: Sequence[str] = SURROGATE_OUTCOMES
) -> pd.DataFrame:
    """The `top` mail domains of the EMAIL surrogates per scrubber, pooled, with the distinct-domain count."""
    pooled, _ = pooled_counters(results, outcomes)
    rows = []
    for (scrubber, label), counter in pooled.items():
        if label != "EMAIL":
            continue
        domains: Counter[str] = Counter()
        for surrogate, count in counter.items():
            match = EMAIL_DOMAIN_RE.search(surrogate)
            domains[match.group(1).casefold() if match else "(no domain)"] += count
        n = sum(domains.values())
        for rank, (domain, count) in enumerate(domains.most_common(top), start=1):
            rows.append(
                {"scrubber": scrubber, "rank": rank, "domain": domain, "spans": count, "share": count / n,
                 "distinct_domains": len(domains)}
            )
    return pd.DataFrame(rows, columns=["scrubber", "rank", "domain", "spans", "share", "distinct_domains"])


def ledger_variety_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Per file: variety of every non-identity replacement string in the ledger, gold-anchored or not."""
    rows = []
    for result in results:
        radar = _radar_of(result)
        if not radar or not radar.get("ledger_replacements"):
            continue
        counter = Counter(radar["ledger_replacements"])  # type: ignore[arg-type]
        stats = variety_stats(counter)
        rows.append(
            {
                **_keys(result),
                "pairs": radar["ledger_pairs"],
                **{column: stats[column] for column in VARIETY_COLUMNS if column != "top1"},
                "top5": ", ".join(f"{value!r} {count}" for value, count in counter.most_common(5)),
            }
        )
    return pd.DataFrame(
        rows, columns=[*KEY_COLUMNS, "pairs", *(column for column in VARIETY_COLUMNS if column != "top1"), "top5"]
    )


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


def gold_value_counter(benchmark: str, *, benchmarks_dir: Path = BENCHMARKS_DIR) -> dict[str, Counter[str]]:
    """Per gold label, `Counter(value -> spans)` over the benchmark's exported documents."""
    return gold_counters(benchmark, benchmarks_dir=benchmarks_dir).values


def pooled_gold_variety_frame(gold_by_benchmark: Mapping[str, GoldCounters]) -> pd.DataFrame:
    """Variety statistics of the gold values per label, pooled over benchmarks, with `scrubber` = `GOLD`.

    The shape of `pooled_variety_frame`, so the two concatenate; `multi_doc_share` counts documents across all the
    benchmarks (their documents never overlap), `placeholder_share` is NaN because gold values are not placeholders.
    """
    values: dict[str, Counter[str]] = defaultdict(Counter)
    docs: dict[str, Counter[str]] = defaultdict(Counter)
    for counters in gold_by_benchmark.values():
        for label, counter in counters.values.items():
            values[label].update(counter)
        for label, counter in counters.docs.items():
            docs[label].update(counter)
    rows = [{"scrubber": GOLD, "label": label, **variety_stats(counter, docs[label])} for label, counter in values.items()]
    return pd.DataFrame(rows, columns=["scrubber", "label", *VARIETY_COLUMNS])


def gold_variety_frame(gold_by_benchmark: Mapping[str, Mapping[str, Counter[str]]]) -> pd.DataFrame:
    """Variety statistics of the gold values per (benchmark, label): the reference the surrogates are held to."""
    rows = [
        {"benchmark": benchmark, "label": label, **variety_stats(counter)}
        for benchmark, by_label in gold_by_benchmark.items()
        for label, counter in by_label.items()
    ]
    return pd.DataFrame(rows, columns=["benchmark", "label", *VARIETY_COLUMNS])


def cross_person_frame(
    results: Iterable[Mapping[str, object]],
    gold_by_benchmark: Mapping[str, Mapping[str, Counter[str]]],
    outcomes: Sequence[str] = (REGENERATED,),
) -> pd.DataFrame:
    """Per (file, label): how often a surrogate equals a gold value of the same label somewhere in the benchmark.

    A regenerated surrogate never equals its own span's value (that would be `kept`), so a hit is an annotated value
    of another span. `cross_person_share` is over spans (a stock surrogate that happens to be a gold value counts
    every time), `distinct_hit_share` over distinct surrogates (each value once). Low-cardinality kinds (dates,
    ages, CVVs) collide by chance; read the two numbers with the gold distinct ratio and the `same_doc_value`
    relation next to them.
    """
    rows = []
    for result in results:
        radar = _radar_of(result)
        if not radar:
            continue
        gold = gold_by_benchmark.get(str(result["benchmark"]), {})
        for label, counter in surrogate_counters(radar, outcomes).items():
            values = gold.get(label, Counter())
            n = sum(counter.values())
            hits = sum(count for surrogate, count in counter.items() if surrogate in values)
            distinct_hits = sum(1 for surrogate in counter if surrogate in values)
            rows.append(
                {
                    **_keys(result),
                    "label": label,
                    "n": n,
                    "gold_hits": hits,
                    "cross_person_share": _ratio(hits, n),
                    "distinct_n": len(counter),
                    "distinct_hits": distinct_hits,
                    "distinct_hit_share": _ratio(distinct_hits, len(counter)),
                }
            )
    return pd.DataFrame(rows, columns=[*KEY_COLUMNS, "label", *CROSS_PERSON_COLUMNS])


def pooled_cross_person_frame(
    results: Iterable[Mapping[str, object]],
    gold_by_benchmark: Mapping[str, Mapping[str, Counter[str]]],
    outcomes: Sequence[str] = (REGENERATED,),
) -> pd.DataFrame:
    """`cross_person_frame` pooled per (scrubber, label) over benchmarks, every distinct surrogate counted once.

    Spans and span hits are summed; the distinct counts are taken over the union of the surrogates, a surrogate
    being a hit when it equals a gold value of its label on any benchmark where the scrubber produced it. Summing the
    per-file distinct counts instead would count a stock value once per benchmark and move with the number of files.
    """
    spans: Counter[tuple[str, str]] = Counter()
    hits: Counter[tuple[str, str]] = Counter()
    distinct: dict[tuple[str, str], set[str]] = defaultdict(set)
    distinct_hits: dict[tuple[str, str], set[str]] = defaultdict(set)
    for result in results:
        radar = _radar_of(result)
        if not radar:
            continue
        gold = gold_by_benchmark.get(str(result["benchmark"]), {})
        scrubber = str(result["scrubber"])
        for label, counter in surrogate_counters(radar, outcomes).items():
            values = gold.get(label, Counter())
            key = (scrubber, label)
            spans[key] += sum(counter.values())
            hits[key] += sum(count for surrogate, count in counter.items() if surrogate in values)
            distinct[key].update(counter)
            distinct_hits[key].update(surrogate for surrogate in counter if surrogate in values)
    rows = [
        {
            "scrubber": scrubber,
            "label": label,
            "n": spans[key],
            "gold_hits": hits[key],
            "cross_person_share": _ratio(hits[key], spans[key]),
            "distinct_n": len(distinct[key]),
            "distinct_hits": len(distinct_hits[key]),
            "distinct_hit_share": _ratio(len(distinct_hits[key]), len(distinct[key])),
        }
        for key in spans
        for scrubber, label in [key]
    ]
    return pd.DataFrame(rows, columns=["scrubber", "label", *CROSS_PERSON_COLUMNS])
