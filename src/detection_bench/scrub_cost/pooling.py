"""Throughput per scrubber tag, pooled over the seven external benchmarks every system ran.

Timings come from the tqdm bar (`scrub_cost.logs`), so they cover the scrub loop only. A rate is pooled over
exactly the seven benchmark runs (total characters / total GPU-seconds), never a median over whichever corpora a
scrubber happened to be given. `commands.cost_comparison_table` and `benchmarks.cost_frontier` both read it, so the
table and the figure cannot disagree. Three accounting rules:

* Runs are keyed on the output path, which every `wrote N rows to ...` line carries; the input path is lost
  wherever a job printed no `detector=... input=...` header, as the sharded PII-RADAR jobs did not.
* Several 09-19 jobs packed thirteen scrub processes onto one A40. Concurrent processes of one slurm task share a
  card, so a task's GPU-seconds is its LONGEST process and its documents the sum over processes -- and a row
  measured that way is not comparable to one measured one process per card, which `complaints_for` says.
* OpenPipe's detection run and its `--mode replace` run are the SAME two generations, rendered differently
  afterwards, so they have one cost: the replace row reads it through `Row.shares_timing_with`.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from ..common.paths import BENCHMARKS_DIR, OUTPUTS_DIR

DEFAULT_RUNS: Final = OUTPUTS_DIR / "scrub_cost" / "runs.csv"
# The PII-RADAR checkpoint we publish. It was never timed on its own: it has the model and architecture of
# `radar_final`, whose one-process-per-A40 re-timing (job 490686) it reports through `Row.shares_timing_with`.
REFERENCE_TAG: Final = "pii_radar"
REFERENCE_TIMING_TAG: Final = "radar_final"
OURS: Final = r"\ours"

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

# How a run was measured, read off the tree its output landed in. A tag's own output tree is PRODUCTION.
# `time_cost_comparison.sbatch` re-times a tag one process per card over the FULL benchmarks into `_cost_timing/`
# (RETIMED), which is how packed timings are superseded without touching the files the eval scored. Two jobs time
# a model on a slice of each benchmark, because a full transformers pass of a 0.6B rewriter is ~200 GPU-h:
# `time_cost_anonymizer_transformers.sbatch` (SAMPLED) and `time_cost_engine_matched.sbatch` (MATCHED, where both
# engines read one byte-identical sample so a speed-up is read off the same documents).
PRODUCTION: Final = "production"
RETIMED: Final = "retimed"
SAMPLED: Final = "sampled"
MATCHED: Final = "matched"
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
PROTOCOL_BY_TREE: Final = {
    "": PRODUCTION,
    TIMING_ROOT: RETIMED,
    f"{TIMING_ROOT}_transformers": SAMPLED,
    f"{TIMING_ROOT}_matched_{TRANSFORMERS}": MATCHED,
    f"{TIMING_ROOT}_matched_{VLLM}": MATCHED,
}
# The protocols that measure the whole corpus, and so may be quoted as a published rate. A pooling call asks
# for ONE comparable family: mixing a sampled rate into a full-population one would report neither.
FULL_PROTOCOLS: Final = frozenset({PRODUCTION, RETIMED})
SAMPLE_PROTOCOLS: Final = frozenset({SAMPLED, MATCHED})


@dataclass(frozen=True)
class Row:
    """A reported system: which scrub output tag it reads, how it is displayed, and where it ran."""

    tag: str
    label: str
    track: str
    device: str = GPU_DEVICE
    # Another row whose re-timed runs this row reports, when its own tag was not re-timed.
    shares_timing_with: str = ""


# Report order. Both Privasis rows are the `--mode replace` runs, because the 4B was only ever scrubbed in that
# mode and the generated length -- not the instruction -- is what a cost row measures.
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
    # The same export with packed batches (`pii_detect/radar_packing.py`), timed by job 512382.
    Row("radar_final_packed", rf"{OURS} (packed)", ""),
)
ROW_BY_TAG: Mapping[str, Row] = MappingProxyType({row.tag: row for row in ROWS})
# The tags a report covers, so a scrubbed output that nothing reports -- an e-mail-obfuscation variant, a story
# corpus, a tag still being trained -- cannot widen a published rate. A row that borrows another tag's
# measurement needs that tag's runs pooled even when the tag is not itself reported.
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

    def merge(self, other: Pooled) -> None:
        """Add another measurement of the same protocol to this one."""
        self.gpu_seconds += other.gpu_seconds
        self.documents += other.documents
        self.characters += other.characters
        self.max_concurrency = max(self.max_concurrency, other.max_concurrency)
        self.benchmarks |= other.benchmarks
        self.protocol = other.protocol

    @property
    def retimed(self) -> bool:
        """Whether this measurement comes from a one-process-per-card re-timing rather than the tag's own runs."""
        return self.protocol == RETIMED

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
    """Document count and total characters of the `text` column of a `.jsonl` file."""
    total, count = 0, 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            total += len(json.loads(line).get("text") or "")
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


def _pool(
    runs: Path,
    chars_by_benchmark: Mapping[str, float],
    tags: Collection[str] | None,
    benchmarks: Collection[str],
    protocols: Collection[str],
    *,
    by_backend: bool,
) -> dict:
    """Pool the ledger rows of the wanted tags, benchmarks and protocols per tag, or per `(tag, backend,
    benchmark)` when `by_backend`, counting one card per slurm task."""
    # (tag, backend, protocol, benchmark, job, task) -> the (elapsed, documents) of processes that shared one card.
    processes: defaultdict[tuple[str, ...], list[tuple[float, int]]] = defaultdict(list)
    with runs.open(encoding="utf-8") as handle:
        for run in csv.DictReader(handle):
            match = OUTPUT_RE.match(run["output_path"])
            if match is None or match["benchmark"] not in benchmarks:
                continue
            if tags is not None and match["tag"] not in tags:
                continue
            protocol = PROTOCOL_BY_TREE.get(match["tree"] or "")
            if protocol not in protocols or not run["elapsed_s"]:
                continue
            backend = (VLLM if ":vllm" in run["cache_key"] else TRANSFORMERS) if by_backend else ""
            key = (match["tag"], backend, protocol, match["benchmark"], run["job_id"], run["task_id"])
            processes[key].append((float(run["elapsed_s"]), int(run["n_done"])))

    # Each (tag, backend) reports one protocol: a re-timing supersedes the tag's own production runs, so it is
    # never pooled together with the packed runs it replaces; nothing else supersedes anything.
    chosen: dict[tuple[str, str], str] = {}
    for tag, backend, protocol, *_ in processes:
        if (tag, backend) not in chosen or protocol == RETIMED:
            chosen[(tag, backend)] = protocol

    pooled: defaultdict[object, Pooled] = defaultdict(Pooled)
    for (tag, backend, protocol, benchmark, _job, _task), shards in processes.items():
        if chosen[(tag, backend)] != protocol:
            continue
        documents = sum(done for _elapsed, done in shards)
        pooled[(tag, backend, benchmark) if by_backend else tag].merge(
            Pooled(
                gpu_seconds=max(elapsed for elapsed, _done in shards),
                documents=documents,
                characters=documents * chars_by_benchmark[benchmark],
                max_concurrency=len(shards),
                benchmarks=frozenset({benchmark}),
                protocol=protocol,
            )
        )
    return dict(pooled)


def pool_runs(
    runs: Path,
    chars_by_benchmark: dict[str, float],
    *,
    tags: Collection[str] | None = REPORTED_TAGS,
    benchmarks: Collection[str] = BENCHMARKS,
    protocols: Collection[str] = FULL_PROTOCOLS,
) -> dict[str, Pooled]:
    """Pool every wanted tag's benchmark runs. `tags` None keeps every tag the output paths name; `protocols` picks
    the comparable family to report, the full-population ones by default."""
    return _pool(runs, chars_by_benchmark, tags, benchmarks, protocols, by_backend=False)


def pool_by_benchmark(
    runs: Path,
    chars_by_benchmark: dict[str, float],
    *,
    tags: Collection[str] | None = REPORTED_TAGS,
    benchmarks: Collection[str] = BENCHMARKS,
    protocols: Collection[str] = FULL_PROTOCOLS,
) -> dict[tuple[str, str, str], Pooled]:
    """`pool_runs` split by `(tag, backend, benchmark)`, as the engine comparison and a mix-matched rate need; the
    protocol is chosen per `(tag, backend)`."""
    return _pool(runs, chars_by_benchmark, tags, benchmarks, protocols, by_backend=True)


def collapse(by_benchmark: Mapping[tuple[str, str, str], Pooled]) -> dict[tuple[str, str], Pooled]:
    """`pool_by_benchmark` summed over its benchmarks, back to one measurement per `(tag, backend)`."""
    pooled: defaultdict[tuple[str, str], Pooled] = defaultdict(Pooled)
    for (tag, backend, _benchmark), entry in by_benchmark.items():
        pooled[(tag, backend)].merge(entry)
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
