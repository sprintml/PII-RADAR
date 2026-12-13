"""Throughput per scrubber tag, pooled over the seven external benchmarks every system ran.

Timings come from `scrub_cost.logs`, i.e. from the tqdm bar, so they cover the scrub loop only: model load and
the JSON write sit outside it. Every scrubber ran the same seven benchmark files, so a rate is pooled over
exactly those runs (total characters / total GPU-seconds) rather than taken as a median over whichever corpora a
scrubber happened to be given.

Three accounting rules, learned the hard way and the reason this keys on the output path:

* A run's `input_path` is only recoverable when its job printed the `detector=... input=...` header. The sharded
  PII-RADAR jobs logged each shard to its own file without one, so those runs were silently dropped and a scrubber
  could go missing without the pooling noticing. The output path survives in the `wrote N rows to ...` line of
  every run, and it names both the benchmark and the tag.
* Several 09-19 jobs packed thirteen scrub processes onto one A40. Summing their elapsed seconds counts the card
  thirteen times; taking one of them as the rate credits the card with idle time it never had. Concurrent
  processes of one slurm task share a card, so a task's GPU-seconds is its LONGEST process and its documents are
  the sum over processes -- and a row measured that way is not comparable to a row measured one process per card,
  which is what `complaints_for` exists to say.
* OpenPipe's detection run and its `--mode replace` run are the SAME two generations, differing only in how the
  tagged output is rendered afterwards (Faker surrogates vs masks), so they have one cost. The re-timed row
  measures the generation once and the replace row reads that measurement through `Row.shares_timing_with`.

`src.detection_bench.commands.cost_comparison_table` renders these numbers as the paper's cost table; `benchmarks.cost_frontier`
plots them against recall. Both read the same pooling so the table and the figure can never disagree.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeVar

from ..common.paths import BENCHMARKS_DIR, OUTPUTS_DIR

# What a pooling call groups by: a tag on its own, or a (tag, backend) pair.
_Key = TypeVar("_Key", str, tuple[str, str])

DEFAULT_RUNS: Final = OUTPUTS_DIR / "scrub_cost" / "runs.csv"
TEXT_COLUMN: Final = "text"
# The PII-RADAR checkpoint we publish. It was never timed on its own: it has the model and architecture of
# `radar_final`, whose one-process-per-A40 re-timing (job 490686) it reports through `Row.shares_timing_with`.
REFERENCE_TAG: Final = "pii_radar"
REFERENCE_TIMING_TAG: Final = "radar_final"
OURS: Final = r"\ours"
PACKED_TIMING_TAG: Final = "radar_final_packed"

MASKER_TRACK: Final = "Maskers"
REWRITER_TRACK: Final = "Rewriters"
CPU_DEVICE: Final = r"CPU $\times$8"
GPU_DEVICE: Final = "A40"

# The common input set: the seven external benchmarks, which every scrubber in the table ran.
BENCHMARKS: tuple[str, ...] = (
    "nemotron_test",
    "pii_masking_300k_validation",
    "privasis_zero_hard",
    "privasis_zero_vanilla",
    "redact_full",
    "spy_legal",
    "spy_medical",
)
BENCHMARK_INPUT: Final = str(BENCHMARKS_DIR / "{benchmark}" / "documents.jsonl")

# Which engine ran a generation: the only record of it is the `:vllm` token a generative scrubber writes into its
# cache key. A system with no generation loop (Presidio, Piiranha, OPF) has nothing for a backend to change and is
# reported under `TRANSFORMERS`, the interpreter it happened to run in.
VLLM: Final = "vllm"
TRANSFORMERS: Final = "transformers"
VLLM_MARKER: Final = ":vllm"


def backend_of(cache_key: str) -> str:
    """The engine behind a run, read off its cache key."""
    return VLLM if VLLM_MARKER in cache_key else TRANSFORMERS


# `bash_scripts/detection_bench/time_cost_comparison.sbatch` re-times a tag one process per card into this throwaway
# tree. Its runs win over the tag's own outputs, which is how the packed PII-RADAR and transformers-Privasis timings
# are superseded without touching the files the eval scored.
TIMING_ROOT: Final = "_cost_timing"
OUTPUT_RE: Final = re.compile(
    rf"""^data/detection_bench/scrubbed/
        (?:(?P<tree>{TIMING_ROOT}[a-z_0-9]*)/)?
        (?P<benchmark>[^/]+)/
        (?:shards/)?
        documents\.(?P<tag>.+?)
        (?:\.\d+-of-\d+)?\.jsonl$""",
    re.VERBOSE,
)

# How a run was measured. A tag's own output tree is PRODUCTION;
# `bash_scripts/detection_bench/time_cost_comparison.sbatch` re-times a tag one process per card over the FULL benchmarks into `_cost_timing/` (RETIMED), and the two
# sampling jobs time a model on a slice of each benchmark, because a full transformers pass of a 0.6B
# rewriter is ~200 GPU-h: `time_cost_anonymizer_transformers.sbatch` into `_cost_timing_transformers/`
# (SAMPLED) and `time_cost_engine_matched.sbatch` into `_cost_timing_matched_<engine>/` (MATCHED, where both
# engines read one byte-identical sample so a speed-up is read off the same documents).
PRODUCTION: Final = "production"
RETIMED: Final = "retimed"
SAMPLED: Final = "sampled"
MATCHED: Final = "matched"

PROTOCOL_BY_TREE: Mapping[str, str] = MappingProxyType(
    {
        "": PRODUCTION,
        TIMING_ROOT: RETIMED,
        f"{TIMING_ROOT}_transformers": SAMPLED,
        f"{TIMING_ROOT}_matched_{TRANSFORMERS}": MATCHED,
        f"{TIMING_ROOT}_matched_{VLLM}": MATCHED,
    }
)
# The protocols that measure the whole corpus, and so may be quoted as a published rate. A pooling call asks
# for ONE comparable family: mixing a sampled rate into a full-population one would report neither.
FULL_PROTOCOLS: Final = frozenset({PRODUCTION, RETIMED})
SAMPLE_PROTOCOLS: Final = frozenset({SAMPLED, MATCHED})
# Within a requested family, a re-timing supersedes the tag's own production runs (see module docstring);
# nothing else supersedes anything, so every other protocol ties.
PROTOCOL_RANK: Mapping[str, int] = MappingProxyType({RETIMED: 1})


def protocol_of(output_path: str) -> str | None:
    """Which protocol a scrub output was measured under, or None when its tree is not a known one."""
    match = OUTPUT_RE.match(output_path)
    if match is None:
        return None
    return PROTOCOL_BY_TREE.get(match["tree"] or "")


@dataclass(frozen=True)
class Row:
    """A reported system: which scrub output tag it reads, how it is displayed, and where it ran."""

    tag: str
    label: str
    track: str
    device: str = GPU_DEVICE
    # Another row whose re-timed runs this row reports, when its own tag was not re-timed (see module docstring).
    shares_timing_with: str = ""


# Report order. Names follow `src.detection_bench.common.plot_utils.FANCY_NAMES`, with one deliberate departure: the
# Privasis rows are both the `--mode replace` runs, because the 4B was only ever scrubbed in that mode and the
# generated length -- not the instruction -- is what a cost row measures. `presidio_t07` is the Presidio configuration
# we publish; the plain `openpipe` run is its detection pass, `openpipe_radar` the replacement one, so OpenPipe appears in
# both tracks with its own measurement in each.
ROWS: tuple[Row, ...] = (
    Row("presidio_t07", "Presidio", MASKER_TRACK, CPU_DEVICE),
    Row("piiranha", "Piiranha", MASKER_TRACK),
    Row("privacy_filter", "OPF", MASKER_TRACK),
    Row("openpipe", "OpenPipe", MASKER_TRACK),
    Row("anonymizer_0_6b", "Anonymizer 0.6B", REWRITER_TRACK),
    Row("anonymizer_4b", "Anonymizer 4B", REWRITER_TRACK),
    Row("privasis_cleaner_replace", "Privasis Cleaner 0.6B", REWRITER_TRACK),
    Row("privasis_cleaner_4b_replace", "Privasis Cleaner 4B", REWRITER_TRACK),
    Row("openpipe_radar", "OpenPipe", REWRITER_TRACK, shares_timing_with="openpipe"),
    Row(REFERENCE_TAG, OURS, "", shares_timing_with=REFERENCE_TIMING_TAG),
    # The same export with packed batches (`src/detection_bench/pii_detect/radar_packing.py`), timed by job 512382.
    Row(PACKED_TIMING_TAG, rf"{OURS} (packed)", ""),
)
ROW_BY_TAG: Mapping[str, Row] = MappingProxyType({row.tag: row for row in ROWS})
# The tags a report covers. `pool_runs` keeps to these by default, so a scrubbed output that nothing reports --
# an e-mail-obfuscation variant, a story corpus, a tag still being trained -- cannot widen a published rate.
# A row that borrows another tag's measurement needs that tag's runs pooled even when the tag is not itself reported.
REPORTED_TAGS: Final = frozenset(row.tag for row in ROWS) | frozenset(
    row.shares_timing_with for row in ROWS if row.shares_timing_with
)


@dataclass
class Pooled:
    """One tag's pooled cost over the benchmarks it covers."""

    gpu_seconds: float = 0.0
    documents: int = 0
    characters: float = 0.0
    max_concurrency: int = 1
    benchmarks: frozenset[str] = frozenset()
    protocol: str = PRODUCTION

    @property
    def retimed(self) -> bool:
        """Whether this measurement comes from a one-process-per-card re-timing rather than the tag's own runs."""
        return self.protocol == RETIMED

    @property
    def sampled(self) -> bool:
        """Whether this measurement covers a slice of each benchmark rather than all of it."""
        return self.protocol in SAMPLE_PROTOCOLS

    @property
    def seconds_per_document(self) -> float:
        return self.gpu_seconds / self.documents

    @property
    def kchars_per_second(self) -> float:
        return self.characters / self.gpu_seconds / 1000.0

    @property
    def gpu_hours_per_million(self) -> float:
        return self.seconds_per_document * 1e6 / 3600.0


def measure_input(path: Path) -> tuple[int, int]:
    """Document count and total characters of the scrubbed column, over a `.jsonl` or a `.json` array."""
    total, count = 0, 0
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                total += len(json.loads(line).get(TEXT_COLUMN) or "")
                count += 1
    else:
        for record in json.loads(path.read_text(encoding="utf-8")):
            total += len(record.get(TEXT_COLUMN) or "")
            count += 1
    if not count:
        raise ValueError(f"no records in {path}")
    return count, total


def benchmark_characters(benchmarks: Collection[str] = BENCHMARKS) -> tuple[dict[str, float], int, int]:
    """Mean characters per document of each benchmark, with the totals a caption quotes."""
    measured = {
        benchmark: measure_input(Path(BENCHMARK_INPUT.format(benchmark=benchmark))) for benchmark in benchmarks
    }
    chars_by_benchmark = {benchmark: total / count for benchmark, (count, total) in measured.items()}
    documents = sum(count for count, _total in measured.values())
    characters = sum(total for _count, total in measured.values())
    return chars_by_benchmark, documents, characters


def _wanted_runs(
    runs: Path,
    tags: Collection[str] | None,
    benchmarks: Collection[str],
    protocols: Collection[str],
) -> Iterator[tuple[Mapping[str, str], re.Match[str], str]]:
    """Every ledger row a pooling call wants, with its parsed output path and its protocol.

    A row is dropped when its output path is not a scrub output, names a benchmark or tag outside the report,
    was measured under a protocol this call did not ask for, or has no elapsed time to pool.
    """
    with runs.open(encoding="utf-8") as handle:
        for run in csv.DictReader(handle):
            match = OUTPUT_RE.match(run["output_path"])
            if match is None or match["benchmark"] not in benchmarks:
                continue
            if tags is not None and match["tag"] not in tags:
                continue
            protocol = PROTOCOL_BY_TREE.get(match["tree"] or "")
            if protocol is None or protocol not in protocols:
                continue
            if not run["elapsed_s"]:
                continue
            yield run, match, protocol


def _chosen_protocols(seen: Collection[tuple[_Key, str]]) -> dict[_Key, str]:
    """The one protocol each key reports, when several were measured: the highest-ranked one present.

    This is what keeps a re-timing from being pooled together with the packed production runs it supersedes.
    """
    chosen: dict[_Key, str] = {}
    for key, protocol in seen:
        current = chosen.get(key)
        if current is None or PROTOCOL_RANK.get(protocol, 0) > PROTOCOL_RANK.get(current, 0):
            chosen[key] = protocol
    return chosen


def _accumulate(
    entry: Pooled,
    shards: list[tuple[float, int]],
    benchmark: str,
    chars_by_benchmark: Mapping[str, float],
    protocol: str,
) -> None:
    """Fold one slurm task's concurrent processes into a running measurement.

    The task's GPU-seconds is its LONGEST process, not their sum: concurrent processes of one task share a card,
    so summing would count that card once per process (see the module docstring).
    """
    documents = sum(done for _elapsed, done in shards)
    entry.gpu_seconds += max(elapsed for elapsed, _done in shards)
    entry.documents += documents
    entry.characters += documents * chars_by_benchmark[benchmark]
    entry.max_concurrency = max(entry.max_concurrency, len(shards))
    entry.benchmarks |= {benchmark}
    entry.protocol = protocol


def pool_runs(
    runs: Path,
    chars_by_benchmark: dict[str, float],
    *,
    tags: Collection[str] | None = REPORTED_TAGS,
    benchmarks: Collection[str] = BENCHMARKS,
    protocols: Collection[str] = FULL_PROTOCOLS,
) -> dict[str, Pooled]:
    """Pool every wanted tag's benchmark runs, counting one card per slurm task.

    A tag re-timed into `TIMING_ROOT` is read from there alone: mixing a re-timed benchmark with an old packed one
    would pool two protocols into a single rate. `tags` None keeps every tag the output paths name. `protocols`
    picks the comparable family to report -- the full-population ones by default.
    """
    # (tag, protocol, benchmark, job, task) -> the concurrent processes that shared one card.
    processes: defaultdict[tuple[str, str, str, str, str], list[tuple[float, int]]] = defaultdict(list)
    for run, match, protocol in _wanted_runs(runs, tags, benchmarks, protocols):
        key = (match["tag"], protocol, match["benchmark"], run["job_id"], run["task_id"])
        processes[key].append((float(run["elapsed_s"]), int(run["n_done"])))

    chosen = _chosen_protocols({(tag, protocol) for tag, protocol, *_ in processes})
    pooled: defaultdict[str, Pooled] = defaultdict(Pooled)
    for (tag, protocol, benchmark, _job, _task), shards in processes.items():
        if chosen[tag] != protocol:
            continue
        _accumulate(pooled[tag], shards, benchmark, chars_by_benchmark, protocol)
    return dict(pooled)


def pool_by_benchmark(
    runs: Path,
    chars_by_benchmark: dict[str, float],
    *,
    tags: Collection[str] | None = REPORTED_TAGS,
    benchmarks: Collection[str] = BENCHMARKS,
    protocols: Collection[str] = FULL_PROTOCOLS,
) -> dict[tuple[str, str, str], Pooled]:
    """`pool_runs` split three ways, by `(tag, backend, benchmark)`.

    The backend split is what a two-table comparison needs, and the per-benchmark split is what a mix-matched rate
    needs (`mix_matched_seconds_per_document`). Within one (tag, backend) the re-timed tree still wins over the
    tag's own outputs, for the reason `pool_runs` gives.
    """
    processes: defaultdict[tuple[str, str, str, str, str, str], list[tuple[float, int]]] = defaultdict(list)
    for run, match, protocol in _wanted_runs(runs, tags, benchmarks, protocols):
        key = (
            match["tag"], backend_of(run["cache_key"]), protocol,
            match["benchmark"], run["job_id"], run["task_id"],
        )
        processes[key].append((float(run["elapsed_s"]), int(run["n_done"])))

    chosen = _chosen_protocols({((tag, backend), protocol) for tag, backend, protocol, *_ in processes})
    pooled: defaultdict[tuple[str, str, str], Pooled] = defaultdict(Pooled)
    for (tag, backend, protocol, benchmark, _job, _task), shards in processes.items():
        if chosen[(tag, backend)] != protocol:
            continue
        _accumulate(pooled[(tag, backend, benchmark)], shards, benchmark, chars_by_benchmark, protocol)
    return dict(pooled)


def collapse(by_benchmark: Mapping[tuple[str, str, str], Pooled]) -> dict[tuple[str, str], Pooled]:
    """`pool_by_benchmark` summed over its benchmarks, back to one measurement per `(tag, backend)`."""
    pooled: defaultdict[tuple[str, str], Pooled] = defaultdict(Pooled)
    for (tag, backend, _benchmark), entry in by_benchmark.items():
        total = pooled[(tag, backend)]
        total.gpu_seconds += entry.gpu_seconds
        total.documents += entry.documents
        total.characters += entry.characters
        total.max_concurrency = max(total.max_concurrency, entry.max_concurrency)
        total.benchmarks |= entry.benchmarks
        total.protocol = entry.protocol
    return dict(pooled)


def mix_matched_seconds_per_document(
    by_benchmark: Mapping[str, Pooled], documents_by_benchmark: Mapping[str, int]
) -> float:
    """Each benchmark's own rate weighted by that benchmark's FULL document count.

    A run that stopped early covers the cheap corpora more thoroughly than the expensive ones, so pooling its raw
    seconds over its raw documents reports the mix it happened to reach rather than the mix every other row was
    measured on. Weighting each benchmark's measured rate by the documents it actually holds removes that.
    """
    weighted = sum(entry.seconds_per_document * documents_by_benchmark[b] for b, entry in by_benchmark.items())
    return weighted / sum(documents_by_benchmark[b] for b in by_benchmark)


def timing_for(row: Row, pooled_by_tag: dict[str, Pooled]) -> Pooled | None:
    """The measurement a row reports: its own re-timed runs, else the re-timed runs of the row it shares a
    generation with, else its own production runs."""
    own = pooled_by_tag.get(row.tag)
    if own is not None and own.retimed:
        return own
    shared = pooled_by_tag.get(row.shares_timing_with) if row.shares_timing_with else None
    if shared is not None and shared.retimed:
        return shared
    return own


def complaints_for(pooled: Pooled, *, benchmarks: Collection[str] = BENCHMARKS) -> list[str]:
    """Why a measurement is not comparable with the others: a shared card, or a missing benchmark."""
    complaints = []
    if pooled.max_concurrency > 1:
        complaints.append(f"{pooled.max_concurrency} processes shared a card")
    missing = sorted(set(benchmarks) - pooled.benchmarks)
    if missing:
        complaints.append(f"missing {', '.join(missing)}")
    return complaints
