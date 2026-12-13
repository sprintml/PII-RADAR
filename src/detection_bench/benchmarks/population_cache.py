"""Per-run disk cache of `replacement.full_population` for mask-coverage runs.

`full_population` re-reads every run's per-document record cache on each call, although a run's score row depends on
that run alone (and on the scored population of its benchmark). Changing the PII-RADAR copy threshold therefore re-read
the records of every masker and rewriter in the tables. Here each run's row and coverage diagnostic are cached next to
the selection caches, keyed on the run's own selection header (code digest, input file stat, scope, copy threshold for
copy-gate systems), so only the runs whose selection cache changed are re-read. The cross-run checks of
`full_population` (one evaluation policy, one input population, one common-scope gold denominator per benchmark) are
replayed on digests stored with each row.

This module is deliberately outside `selection.policy_info`: editing it must not discard the selection caches.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from uuid import uuid4

import pandas as pd

from . import replacement
from . import selection as s

# Beside each run's per-document record cache, so a run evaluated under another cache root keeps its rows there too.
CACHE_SUBDIR = "population_rows_v1"
MASK_COVERAGE_POLICY = "mask_coverage_v1"
SCOPE_POLICIES = ("common", "per_scrubber")
POLICY_KEYS = ("version", "code_sha256", "tokenizer", "kinds", "scope_systems", "explicit_scope", "scoring_policy",
               "supported_types_only")


@lru_cache(maxsize=1)
def _module_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=list).encode()).hexdigest()


def _plain(value: object) -> object:
    # Pandas hands back NumPy scalars; NaN survives as JSON's NaN literal, so the frames round-trip unchanged.
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Not JSON serialisable: {value!r}")


def _population_digest(keys: Collection[tuple] | None) -> str | None:
    return None if keys is None else _digest(sorted(keys))


def _policy(header: Mapping, scope_policy: str) -> str:
    keys = POLICY_KEYS if scope_policy == "common" else tuple(k for k in POLICY_KEYS if k != "kinds")
    return json.dumps({k: header.get(k) for k in keys}, sort_keys=True)


def _run_entry(run: Mapping, *, counts_key: str, scope_policy: str, population: frozenset | None,
               include_estimated: bool, force: bool) -> dict:
    """The run's own `full_population` row and diagnostic, plus digests of its inputs and gold; cached."""
    records = Path(run["records_path"])
    stat = records.stat()
    key = {"module": _module_digest(), "header": run["header"], "records_path": str(records.resolve()),
           "records_size": stat.st_size, "records_mtime_ns": stat.st_mtime_ns, "counts_key": counts_key,
           "scope_policy": scope_policy, "include_estimated": include_estimated,
           "population": _population_digest(population)}
    cache_dir = records.parent / CACHE_SUBDIR
    cache_path = cache_dir / f"{run['benchmark']}.{run['scrubber']}.{_digest(key)[:16]}.json"
    if not force and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            return cached
    docs = replacement._read_documents(run, counts_key)
    gold = sorted([list(doc_key), [docs[doc_key][counts_key][f"gold_{level}"] for level in s.LEVELS]]
                  for doc_key in docs)
    single = None if population is None else {run["benchmark"]: population}
    rows, diagnostics = replacement.full_population(
        [run], [run["scrubber"]], counts_key=counts_key, scope_policy=scope_policy, population=single,
        include_estimated=include_estimated)
    entry = {"key": key, "inputs": _digest(sorted(docs)), "gold": _digest(gold),
             "row": rows.to_dict("records")[0], "diagnostic": diagnostics.to_dict("records")[0]}
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(f".{uuid4().hex}.partial")
    temporary.write_text(json.dumps(entry, default=_plain) + "\n", encoding="utf-8")
    temporary.replace(cache_path)
    return entry


def _run_entry_job(job: tuple[Mapping, frozenset | None], **kwargs: object) -> dict:
    run, population = job
    return _run_entry(run, population=population, **kwargs)


def full_population(results: Sequence[Mapping], systems: Collection[str] | None = None, *,
                    counts_key: str = "counts", scope_policy: str = "common",
                    population: Mapping[str, Collection[tuple]] | None = None, include_estimated: bool = False,
                    workers: int = 1, force: bool = False
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`replacement.full_population` for mask-coverage runs, reading only the runs without a cached row.

    Returns the same score and diagnostic frames. Runs under another scoring policy fall through to
    `replacement.full_population` uncached.
    """
    if any(run["header"].get("scoring_policy") != MASK_COVERAGE_POLICY for run in results):
        return replacement.full_population(results, systems, counts_key=counts_key, scope_policy=scope_policy,
                                           population=population, include_estimated=include_estimated)
    if scope_policy not in SCOPE_POLICIES:
        raise ValueError(f"Unknown scope policy {scope_policy!r}")
    systems = sorted(set(systems or [run["scrubber"] for run in results]))
    benchmarks = sorted({run["benchmark"] for run in results})
    runs_by_benchmark = {b: [r for r in results if r["benchmark"] == b and r["scrubber"] in systems]
                         for b in benchmarks}
    for benchmark, runs in runs_by_benchmark.items():
        if len({r["scrubber"] for r in runs}) != len(runs):
            raise ValueError(f"Duplicate runs on {benchmark}")
        if population is not None and benchmark not in population:
            raise ValueError(f"No shared population for {benchmark}")
        if len({_policy(r["header"], scope_policy) for r in runs}) > 1:
            raise ValueError(f"Incompatible evaluation policies or category scopes on {benchmark}")
    jobs = [(run, None if population is None else frozenset(population[benchmark]))
            for benchmark, runs in runs_by_benchmark.items() for run in runs]
    options = dict(counts_key=counts_key, scope_policy=scope_policy, include_estimated=include_estimated,
                   force=force)
    job = partial(_run_entry_job, **options)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            entries = list(pool.map(job, jobs))
    else:
        entries = [job(item) for item in jobs]
    entry_by_run = {(run["benchmark"], run["scrubber"]): entry for (run, _), entry in zip(jobs, entries)}
    joined = ",".join(systems)
    rows, diagnostics = [], []
    for benchmark, runs in runs_by_benchmark.items():
        inputs = {entry_by_run[benchmark, r["scrubber"]]["inputs"] for r in runs}
        if len(inputs) > 1:
            raise ValueError(f"Mismatched input populations on {benchmark}")
        gold = {entry_by_run[benchmark, r["scrubber"]]["gold"] for r in runs}
        if scope_policy == "common" and counts_key != "supported_counts" and len(gold) > 1:
            raise ValueError(f"Mismatched common-scope gold denominators on {benchmark}")
        for run in runs:
            entry = entry_by_run[benchmark, run["scrubber"]]
            rows.append({**entry["row"], "systems": joined})
            diagnostics.append({**entry["diagnostic"], "systems": joined})
        diagnostics.extend(dict(benchmark=benchmark, scrubber=system, status="missing", systems=joined)
                           for system in sorted(set(systems) - {r["scrubber"] for r in runs}))
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)
