"""Re-apply PII-RADAR's copy threshold to the gate it recorded, and score every threshold without the model.

A PII-RADAR run edits the tokens whose gate probability P(copy) falls under one ``copy_thr`` (``--score-threshold`` is
its complement) and writes the gate itself to ``radar_copy_probabilities``: per document the ``[start, end, p]``
triples of every token under ``STORED_COPY_PROBABILITY_CEILING`` (`pii_detect.radar.sparse_gate`). The gate is a
plain sigmoid over the backbone, independent of the threshold, so the spans the run *would* have gated at any
other threshold up to the ceiling follow from the column alone: a token absent from it is copied at every one of
them. What does not follow is the rewrite -- the CTC decode of a span depends on where the gate cut it -- so this
module scores the gate only, the way a masker is scored: every gated run becomes one ``[MASKED_PII]`` span in a
copy of the record and the usual accumulators (`eval.SpanAccumulator` on the aligned track, `mask_confusion`
precision) judge it against the gold spans. At the run's own threshold that is exactly the ``radar_redact``
rendering of the same gate; the ledger-based numbers of the rewrite stay in `eval` at that one threshold.

Both families of scrubbed files are swept, because PII-RADAR is run on both. A **benchmark** file
(``data/detection_bench/scrubbed/<benchmark>/documents.<scrubber>.jsonl``) carries its own gold spans, so it is scored exactly as
`eval.evaluate_benchmark_file` scores a masker. A **story corpus** file
(``data/detection_bench/scrubbed/{external,ours,mock}/<split>.<scrubber>.jsonl``, the privasis_english and mockaroo_world stories
among them) has no spans: its ground truth is the ``user_id`` profile (`profile_values.resolve_gt_source`) and the
numbers are the leak-metrics ones, so only the record accumulator runs there and ``span_eval`` stays None. Template
duplicates are dropped for a corpus file, as `leak_metrics.evaluate_scrubbed_file` drops them.

Every file is also cut into a **calibration** tenth and an **evaluation** nine tenths, so a threshold can be chosen
without being scored on the data that chose it: `record_split` hashes each record's own id, which puts a record in
the same half for every scrubber and every rerun. `calibrated_frame` is the protocol -- pick the threshold that
maximises a metric on the calibration split, report that metric on the evaluation split -- next to the evaluation
split's own best (the oracle it cannot beat) and the run's default.

One pass over a file feeds every threshold of the grid at once, and the results are cached as
``<benchmark>.<scrubber>.copy_thresholds.json`` next to the benchmark eval caches (story corpora:
``<dir>.<split>.<scrubber>.copy_thresholds.json`` under ``data/detection_bench/eval/story_copy_thresholds``), one result per
threshold in the shape `eval.evaluate_or_load` returns plus ``copy_threshold``, so the notebooks read the sweep
like any other cached eval and `kind_scope` applies to the benchmark half unchanged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from ..common.email_forms import strip_email_variant_suffix
from ..common.env import DATA_UNIVERSE
from ..common.jsonl import iter_deduplicated, read_jsonl
from ..common.paths import (
    BENCHMARK_EVAL_DIR,
    EVAL_DIR,
    SCRUBBED_DIR,
    split_scrubbed_stem,
)
from ..common.scrubber_names import (
    base_scrubber,
    is_rewrite_scrubber,
    presidio_threshold,
)
from ..pii_detect.base import PIIDetection
from ..pii_detect.masking_utils import mask_text_with_detections
from ..pii_detect.radar import (
    COPY_PROBABILITIES_COLUMN,
    PROFILES_COLUMN,
    REDACT_LABEL,
    REPLACEMENTS_COLUMN,
    STORED_COPY_PROBABILITY_CEILING,
)
from ..random_split.leak_metrics import ScrubbedFileAccumulator, default_classify
from .eval import (
    ALIGNED_TRACK,
    EVAL_VERSION,
    PRECISION_FROM_MASKS,
    STRICT,
    SpanAccumulator,
    _ratio,
    file_frame,
    label_recall_frame,
    source_stamp,
)
from .gold_anchor import anchor_record_spans
from .registry import EVAL_BENCHMARK_NAMES, classify_benchmark_dir

logger = logging.getLogger(__name__)

# The grid every sweep is scored on: every tenth, then 0.99, 0.995 and 0.999, the corner where the gate has all but
# stopped copying. `copy_thr` is a cutoff on P(copy) with the edits *below* it, so the top of the grid is the
# aggressive end (highest recall, lowest precision) and the last point is the storage ceiling itself. The model's
# own default sits in the middle. A calibration that lands on the last point is a sign the optimum lies beyond what
# the stored gate can answer for.
COPY_THRESHOLDS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.995, 0.999)
DEFAULT_COPY_THRESHOLD = 0.5
# Bump when the gating, the record rewrite or the result shape changes; another version is recomputed.
# 2: the calibration / evaluation split, and the grid of tenths.
# 3: Privasis gold spans lose their ``Label: `` prefix before scoring, as in `eval` (EVAL_VERSION 8).
# 4: every gold span re-anchored onto its value, as in `eval` (EVAL_VERSION 9, `gold_anchor`).
# 5: partial-disclosure card spans retired from the gold, as in `eval` (EVAL_VERSION 11, `gold_anchor`).
# 6: gold labels re-derived from `source_label`, as in `eval` (EVAL_VERSION 12, `gold_label`).
# 7: gold spans that annotate no personal data retired, as in `eval` (EVAL_VERSION 13, `gold_sensitivity`).
# 8: the token-level counters, as in `eval` (EVAL_VERSION 14, `token_outcomes` / `token_confusion`).
# 9: the containment spills, token coverage states and character counters, as in `eval` (EVAL_VERSION 15).
# 10: `char_full`, the characters of the fully removed spans, as in `eval` (EVAL_VERSION 16), so the swept gate
#     carries the strict character recall the character-level threshold ablation reads.
SWEEP_VERSION = 10
SWEEP_SUFFIX = ".copy_thresholds.json"
PARTIAL_SUFFIX = ".partial"
RESULTS_KEY = "result_by_threshold"
THRESHOLD_KEY = "copy_threshold"
SCORE_THRESHOLD_KEY = "score_threshold"
ROWS_WITHOUT_GATE_KEY = "rows_without_gate"
# The header (versions, universe, source stamp, thresholds) precedes the results in the cache file; 64 KB covers it.
CACHE_HEADER_BYTES = 1 << 16
# The sweep keeps no examples: twelve copies of the per-document example buckets would dwarf the counts.
SWEEP_MAX_EXAMPLES = 0
TEXT_COLUMN = "text"
SCRUBBED_COLUMN = "scrubbed_text"
# The run's own rendering of the gate is replaced by the re-thresholded masks; its ledger and profiles describe that
# rendering and would otherwise route the record through the rewriter accounting.
DROPPED_COLUMNS = frozenset({REPLACEMENTS_COLUMN, PROFILES_COLUMN, COPY_PROBABILITIES_COLUMN})
DETECTOR_NAME = "radar"
GateTriple = tuple[int, int, float]

# Every file is cut in two: a threshold is chosen on `CALIBRATION_SPLIT` and reported on `EVAL_SPLIT`, so no number
# is read off the records that picked it.
CALIBRATION_SPLIT = "calibration"
EVAL_SPLIT = "eval"
SPLITS: tuple[str, ...] = (CALIBRATION_SPLIT, EVAL_SPLIT)
SPLIT_KEY = "split"
SPLITS_KEY = "by_split"
HELDOUT_FRACTION = 0.1
# The hash is taken over this many buckets, so a fraction is exact to the third decimal.
SPLIT_BUCKETS = 1000
# The record fields that identify a document, in the order the evaluators already try them.
ID_FIELDS = ("sample_id", "user_id")

# The two families of scrubbed files, told apart by the directory a file sits in.
BENCHMARK_FAMILY = "benchmark"
CORPUS_FAMILY = "corpus"
# `random_split` is the fourth story directory; it is swept like the other three when it holds radar outputs.
CORPUS_DIRS: tuple[str, ...] = ("external", "ours", "mock", "random_split")
STORY_SWEEP_DIR = EVAL_DIR / "story_copy_thresholds"
CORPUS_GLOB = "*.jsonl"
# A corpus file repeats each story template across profiles; the leak metrics judge the first record of each
# template, and the sweep follows so its numbers sit next to `scrub_eval.ipynb`'s.
DEDUP_TEMPLATES = True


def threshold_key(copy_thr: float) -> str:
    return f"{copy_thr:g}"


def score_threshold(copy_thr: float) -> float:
    """`--score-threshold` spelling of a copy threshold: the minimum edit confidence, rounded past float noise."""
    return round(1.0 - copy_thr, 6)


def check_threshold(copy_thr: float) -> float:
    """A threshold the stored gate can answer for; above the ceiling the absent tokens' verdict is unknown."""
    if not 0.0 <= copy_thr <= STORED_COPY_PROBABILITY_CEILING:
        raise ValueError(f"copy threshold must lie in [0, {STORED_COPY_PROBABILITY_CEILING}], got {copy_thr}")
    return float(copy_thr)


def parse_gate(raw: object) -> list[GateTriple]:
    """The stored triples of one record, as written by `pii_detect.radar.gate_column`; None or '' is an empty gate."""
    if raw is None or raw == "":
        return []
    triples = json.loads(raw) if isinstance(raw, str) else raw
    return [(int(start), int(end), float(probability)) for start, end, probability in triples]  # type: ignore[union-attr]


def gated_detections(
    text: str, gate: Sequence[GateTriple], copy_thr: float, *, detector_name: str = DETECTOR_NAME
) -> list[PIIDetection]:
    """One untyped detection per run of stored tokens under ``copy_thr``, in character coordinates.

    Mirrors `pii_detect.radar.redact_detections` on the sparse column: consecutive gated tokens form one run when the
    next one starts at or before the previous one's end (a copied token between them is either stored above the
    threshold or absent, and both break the run), the run is trimmed to its non-blank core and dropped when nothing
    is left, and its score is the run's edit confidence ``1 - min P(copy)``. Triples are read in stored (token) order.
    """
    check_threshold(copy_thr)
    runs: list[list[GateTriple]] = []
    for triple in gate:
        if triple[2] >= copy_thr:
            continue
        if runs and triple[0] <= runs[-1][-1][1]:
            runs[-1].append(triple)
        else:
            runs.append([triple])
    detections: list[PIIDetection] = []
    for run in runs:
        start, end = run[0][0], max(token_end for _, token_end, _ in run)
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start >= end:
            continue
        detections.append(
            PIIDetection(
                pii_type=REDACT_LABEL,
                value=text[start:end],
                start=start,
                end=end,
                score=1.0 - min(probability for _, _, probability in run),
                detector_name=detector_name,
            )
        )
    return detections


def gated_record(record: Mapping[str, object], copy_thr: float, gate: Sequence[GateTriple] | None = None) -> dict:
    """The record as a masker would have written it at ``copy_thr``: gated runs masked, the run's own rendering gone.

    ``gate`` is the parsed column when the caller already has it (one parse serves every threshold of a sweep).
    """
    text = str(record.get(TEXT_COLUMN) or "")
    triples = parse_gate(record.get(COPY_PROBABILITIES_COLUMN)) if gate is None else gate
    masked = mask_text_with_detections(text, gated_detections(text, triples, copy_thr))
    return {**{key: value for key, value in record.items() if key not in DROPPED_COLUMNS}, SCRUBBED_COLUMN: masked}


def run_agreement(record: Mapping[str, object], copy_thr: float = DEFAULT_COPY_THRESHOLD) -> dict[str, bool | None]:
    """Whether the stored gate re-thresholded at the run's own ``copy_thr`` reproduces what the run wrote.

    ``masks``: the re-masked text equals the record's ``scrubbed_text`` (a ``redact``-mode record, whose output is
    exactly that masking; None when a ledger is present, since a rewrite's text is not a masking). ``ledger``: the
    gated span texts equal the ledger's originals in order (a ``radar``-mode record; the ledger applies the same
    whitespace trim; None without a ledger).
    """
    text = str(record.get(TEXT_COLUMN) or "")
    detections = gated_detections(text, parse_gate(record.get(COPY_PROBABILITIES_COLUMN)), copy_thr)
    scrubbed = record.get(SCRUBBED_COLUMN)
    ledger_raw = record.get(REPLACEMENTS_COLUMN)
    ledger = json.loads(ledger_raw) if isinstance(ledger_raw, str) else ledger_raw
    # A record with a ledger is a rewrite: its scrubbed text holds surrogates, not masks, so the mask comparison
    # would say nothing about the gate and is skipped rather than reported as a disagreement.
    return {
        "masks": None
        if scrubbed is None or ledger is not None
        else mask_text_with_detections(text, detections) == scrubbed,
        "ledger": None
        if ledger is None
        else [detection.value for detection in detections] == [str(entry["original"]) for entry in ledger],
    }


def has_gate(path: Path) -> bool:
    """Whether a scrubbed file carries the gate column, judged from its first record."""
    for record in read_jsonl(path):
        return COPY_PROBABILITIES_COLUMN in record
    return False


def record_key(record: Mapping[str, object], index: int) -> str:
    """The identity a record is split on: its own id where it has one, else its position in the file."""
    for field in ID_FIELDS:
        value = record.get(field)
        if value not in (None, ""):
            return str(value)
    return str(index)


def record_split(
    record: Mapping[str, object], index: int, *, fraction: float = HELDOUT_FRACTION, buckets: int = SPLIT_BUCKETS
) -> str:
    """Which half a record belongs to, from a stable hash of `record_key`.

    Deliberately not `hash()`, which is salted per process, and deliberately keyed on the document rather than on
    the line number: the same document then lands in the same half for every scrubber, every threshold and every
    rerun, so two scrubbers' calibrated thresholds are chosen on the same records and their evaluation halves are
    the same documents.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"the held-out fraction must lie strictly between 0 and 1, got {fraction}")
    digest = hashlib.blake2b(record_key(record, index).encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % buckets
    return CALIBRATION_SPLIT if bucket < round(fraction * buckets) else EVAL_SPLIT


def classify_file(path: Path) -> tuple[str, str, str, str]:
    """``(family, benchmark, dataset, data_type)`` of a scrubbed file, from the directory it sits in.

    A benchmark directory is one the registry knows; the four story directories are the corpus family, where
    `leak_metrics.default_classify` names the rows and the split stands in for the benchmark column so the two
    families tabulate alike.
    """
    directory = path.parent.name
    classified = classify_benchmark_dir(directory)
    if classified is not None:
        return (BENCHMARK_FAMILY, directory, *classified)
    if directory in CORPUS_DIRS:
        dataset, data_type, _ = default_classify(path)
        return CORPUS_FAMILY, data_type, dataset, data_type
    raise ValueError(
        f"{path} is under neither a benchmark directory ({EVAL_BENCHMARK_NAMES}) nor a story directory ({CORPUS_DIRS})"
    )


def sweep_file(
    path: Path,
    thresholds: Sequence[float] = COPY_THRESHOLDS,
    *,
    max_examples: int | None = SWEEP_MAX_EXAMPLES,
    dedup_templates: bool = DEDUP_TEMPLATES,
    heldout_fraction: float = HELDOUT_FRACTION,
) -> dict[str, dict]:
    """The masker-style evaluation of one scrubbed file at every threshold and on both splits, from a single pass.

    Keyed by `threshold_key`; each value carries the file's identity, ``copy_threshold``, ``rows_without_gate`` (the
    records that carried no column -- an output of a run before the column existed gates nothing, so such a file
    scores as if the gate never fired rather than failing) and ``by_split``, holding an
    `eval.evaluate_benchmark_file`-shaped ``record_eval`` / ``span_eval`` pair per split. A story corpus has no gold
    spans, so its ``span_eval`` is None and only the leak metrics of ``record_eval`` are filled.

    The splits partition the records, so scoring both costs no more than scoring the file once.
    """
    path = Path(path)
    family, benchmark, dataset, data_type = classify_file(path)
    _, scrubber = split_scrubbed_stem(path)
    grid = tuple(check_threshold(copy_thr) for copy_thr in thresholds)
    if len(set(grid)) != len(grid):
        raise ValueError(f"thresholds must be distinct, got {thresholds}")
    # The span accumulator is built without a scrubber name on purpose: the gated record is a masker's output, and
    # the rewriter accounting (diff precision, surrogate analysis) would misread it.
    record_accumulators = {
        split: {t: ScrubbedFileAccumulator(path, max_examples=max_examples) for t in grid} for split in SPLITS
    }
    span_accumulators = (
        {split: {t: SpanAccumulator(benchmark, scrubber=None, max_examples=max_examples) for t in grid} for split in SPLITS}
        if family == BENCHMARK_FAMILY
        else {}
    )
    deduplicated = family == CORPUS_FAMILY and dedup_templates
    rows_without_gate = kept = 0
    for index, record in enumerate(iter_deduplicated(path) if deduplicated else read_jsonl(path)):
        kept += 1
        if family == BENCHMARK_FAMILY:
            record = anchor_record_spans(record, benchmark)
        if COPY_PROBABILITIES_COLUMN not in record:
            rows_without_gate += 1
        gate = parse_gate(record.get(COPY_PROBABILITIES_COLUMN))
        split = record_split(record, index, fraction=heldout_fraction)
        for copy_thr in grid:
            view = record_accumulators[split][copy_thr].add(gated_record(record, copy_thr, gate))
            if view is not None and span_accumulators:
                span_accumulators[split][copy_thr].add(view)
    duplicates = (sum(1 for _ in read_jsonl(path)) - kept) if deduplicated else 0
    if rows_without_gate:
        logger.warning("%s: %d records carry no %s column", path, rows_without_gate, COPY_PROBABILITIES_COLUMN)
    return {
        threshold_key(copy_thr): {
            "family": family,
            "benchmark": benchmark,
            "dataset": dataset,
            "data_type": data_type,
            "scrubber": scrubber,
            "file": str(path),
            THRESHOLD_KEY: copy_thr,
            ROWS_WITHOUT_GATE_KEY: rows_without_gate,
            "heldout_fraction": heldout_fraction,
            SPLITS_KEY: {
                split: {
                    "record_eval": record_accumulators[split][copy_thr].result(
                        dataset=dataset,
                        data_type=data_type,
                        scrubber=scrubber,
                        file=str(path),
                        # The duplicate count belongs to the file, not to a half of it; it is reported on the
                        # evaluation split so summing the two halves does not double it.
                        duplicate_records=duplicates if split == EVAL_SPLIT else 0,
                    ),
                    "span_eval": span_accumulators[split][copy_thr].result() if span_accumulators else None,
                }
                for split in SPLITS
            },
        }
        for copy_thr in grid
    }


def corpus_files(
    directories: Sequence[str] = CORPUS_DIRS, *, scrubbed_dir: Path = SCRUBBED_DIR
) -> list[Path]:
    """Every scrubbed story file on disk, in name order, the way `eval.benchmark_files` lists the benchmarks.

    The e-mail-obfuscation variants (`*_at`, `*_at_spaced`) are the same stories with only the e-mail format
    changed; `scrub_eval.ipynb` leaves them out of its tables and so does the sweep.
    """
    return sorted(
        path
        for directory in directories
        for path in (scrubbed_dir / directory).glob(CORPUS_GLOB)
        if strip_email_variant_suffix(split_scrubbed_stem(path)[0]) == split_scrubbed_stem(path)[0]
    )


def sweepable_files(
    scrubbers: Collection[str] | None = None,
    *,
    families: Collection[str] = (BENCHMARK_FAMILY, CORPUS_FAMILY),
    scrubbed_dir: Path = SCRUBBED_DIR,
) -> list[Path]:
    """Every scrubbed file of the wanted families and scrubbers that actually carries the gate column."""
    from .eval import benchmark_files

    paths: list[Path] = []
    if BENCHMARK_FAMILY in families:
        paths += benchmark_files(scrubbed_dir=scrubbed_dir)
    if CORPUS_FAMILY in families:
        paths += corpus_files(scrubbed_dir=scrubbed_dir)
    return [
        path
        for path in paths
        if (scrubbers is None or split_scrubbed_stem(path)[1] in scrubbers) and has_gate(path)
    ]


# --- Cache -----------------------------------------------------------------------------------------------


def cache_dir_for(scrubbed_path: Path) -> Path:
    """Where a file's sweep is cached: next to the benchmark evals, or under the story directory for a corpus."""
    family, *_ = classify_file(Path(scrubbed_path))
    return BENCHMARK_EVAL_DIR if family == BENCHMARK_FAMILY else STORY_SWEEP_DIR


def cache_path_for(scrubbed_path: Path, cache_dir: Path | None = None) -> Path:
    """The sweep cache of one scrubbed file; `cache_dir` None picks the directory of its family.

    A benchmark's name is `<benchmark>.<scrubber>` (its split is always ``documents``); a story corpus needs the
    split too, since one directory holds many of them: `<dir>.<split>.<scrubber>`.
    """
    scrubbed_path = Path(scrubbed_path)
    family, *_ = classify_file(scrubbed_path)
    split, scrubber = split_scrubbed_stem(scrubbed_path)
    directory = scrubbed_path.parent.name
    stem = f"{directory}.{scrubber}" if family == BENCHMARK_FAMILY else f"{directory}.{split}.{scrubber}"
    return (cache_dir if cache_dir is not None else cache_dir_for(scrubbed_path)) / f"{stem}{SWEEP_SUFFIX}"


def _cache_header(cache_path: Path) -> dict[str, object] | None:
    """The cache payload without the results, parsed from the head of the file; None when the layout is not ours."""
    with open(cache_path, "rb") as handle:
        head = handle.read(CACHE_HEADER_BYTES).decode("utf-8", errors="ignore")
    cut = head.find(f', "{RESULTS_KEY}": ')
    return json.loads(head[:cut] + "}") if cut >= 0 else None


def is_cached(
    scrubbed_path: Path, thresholds: Sequence[float] = COPY_THRESHOLDS, *, cache_dir: Path | None = None
) -> bool:
    """Whether a current sweep covering every requested threshold exists, judged from the cache header alone."""
    cache_path = cache_path_for(scrubbed_path, cache_dir)
    if not cache_path.exists():
        return False
    header = _cache_header(cache_path)
    return (
        header is not None
        and header.get("sweep_version") == SWEEP_VERSION
        and header.get("eval_version") == EVAL_VERSION
        and header.get("data_universe") == DATA_UNIVERSE
        and header.get("source") == source_stamp(scrubbed_path)
        and {threshold_key(t) for t in thresholds} <= set(header.get("thresholds") or ())
    )


def load_cached(
    scrubbed_path: Path, thresholds: Sequence[float] = COPY_THRESHOLDS, *, cache_dir: Path | None = None
) -> list[dict] | None:
    """The cached results for the requested thresholds, in that order; None when absent or stale."""
    if not is_cached(scrubbed_path, thresholds, cache_dir=cache_dir):
        return None
    payload = json.loads(cache_path_for(scrubbed_path, cache_dir).read_text(encoding="utf-8"))
    return [payload[RESULTS_KEY][threshold_key(t)] for t in thresholds]


def sweep_or_load(
    scrubbed_path: Path,
    thresholds: Sequence[float] = COPY_THRESHOLDS,
    *,
    cache_dir: Path | None = None,
    force: bool = False,
) -> list[dict]:
    """Cached sweep of one scrubbed benchmark file, one result per threshold in the given order.

    Recomputed when the source, the eval or the sweep changed or a requested threshold is missing; a recompute
    scores the union of the requested grid and `COPY_THRESHOLDS`, so the standard grid is always on disk.
    """
    scrubbed_path = Path(scrubbed_path)
    if not force:
        cached = load_cached(scrubbed_path, thresholds, cache_dir=cache_dir)
        if cached is not None:
            return cached
    stamp = source_stamp(scrubbed_path)
    grid = sweep_grid(thresholds)
    stored = _store(scrubbed_path, grid, sweep_file(scrubbed_path, grid), stamp, cache_dir)
    return [stored[threshold_key(t)] for t in thresholds]


def sweep_or_load_many(
    scrubbed_paths: Iterable[Path],
    *,
    workers: int,
    thresholds: Sequence[float] = COPY_THRESHOLDS,
    cache_dir: Path | None = None,
    force: bool = False,
) -> list[list[dict]]:
    """`sweep_or_load` of every path, in order, with the stale files' thresholds spread over `workers` processes.

    A sweep is one evaluation of the file per threshold, so one large uncached file (Nemotron's 100k documents) used
    to hold a whole notebook run on a single core while the other workers idled. Here each stale file's grid is cut
    into as many chunks as the workers can share (`threshold_chunks`), every chunk is one task scoring the file at
    its thresholds, and the chunks are merged back into the one cache file `sweep_or_load` would have written.
    Cached files are loaded in the calling process and never touch the pool.
    """
    paths = [Path(path) for path in scrubbed_paths]
    loaded: dict[int, list[dict]] = {}
    if not force:
        for index, path in enumerate(paths):
            cached = load_cached(path, thresholds, cache_dir=cache_dir)
            if cached is not None:
                loaded[index] = cached
    stale = [index for index in range(len(paths)) if index not in loaded]
    if stale:
        grid = sweep_grid(thresholds)
        chunks = threshold_chunks(grid, math.ceil(max(1, workers) / len(stale)))
        # The stamp is taken before scoring, so a file rewritten underneath the sweep invalidates the result.
        stamp_by_index = {index: source_stamp(paths[index]) for index in stale}
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(stale) * len(chunks)))) as pool:
            futures_by_index = {
                index: [pool.submit(sweep_file, paths[index], chunk) for chunk in chunks] for index in stale
            }
            for index, futures in futures_by_index.items():
                results: dict[str, dict] = {}
                for future in futures:
                    results.update(future.result())
                stored = _store(paths[index], grid, results, stamp_by_index[index], cache_dir)
                loaded[index] = [stored[threshold_key(t)] for t in thresholds]
    return [loaded[index] for index in range(len(paths))]


def sweep_grid(thresholds: Sequence[float]) -> tuple[float, ...]:
    """The grid a recompute scores: the requested thresholds first, then the standard ones they leave out."""
    return tuple(dict.fromkeys((*thresholds, *COPY_THRESHOLDS)))


def threshold_chunks(grid: Sequence[float], n_chunks: int) -> list[tuple[float, ...]]:
    """`grid` dealt round-robin into at most `n_chunks` non-empty chunks (never more chunks than thresholds)."""
    n_chunks = max(1, min(n_chunks, len(grid)))
    return [tuple(grid[offset::n_chunks]) for offset in range(n_chunks)]


def _store(
    scrubbed_path: Path, grid: Sequence[float], results: Mapping[str, dict], stamp: Mapping[str, object], cache_dir: Path | None
) -> dict[str, dict]:
    """Write the sweep cache of one file atomically; returns the results in their JSON form.

    The JSON form (integer dict keys become strings) is handed back so cache hits and misses look alike.
    """
    payload = {
        "sweep_version": SWEEP_VERSION,
        "eval_version": EVAL_VERSION,
        "data_universe": DATA_UNIVERSE,
        "source": stamp,
        "thresholds": [threshold_key(t) for t in grid],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        RESULTS_KEY: results,
    }
    cache_path = cache_path_for(scrubbed_path, cache_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial = cache_path.with_name(cache_path.name + PARTIAL_SUFFIX)
    serialized = json.dumps(payload, ensure_ascii=False)
    partial.write_text(serialized, encoding="utf-8")
    os.replace(partial, cache_path)
    return json.loads(serialized)[RESULTS_KEY]


# --- DataFrames over many sweep results ------------------------------------------------------------------


def restrict_sweep_results(
    results: Iterable[Mapping[str, object]], kinds: Collection[str] | None, *, claimed: bool = True
) -> list[Mapping[str, object]]:
    """`kind_scope` applied inside each sweep result, split by split.

    The scope filters span evaluations, and a sweep result keeps one per split rather than one at the top level,
    so `kind_scope.restrict_results` cannot be handed these directly. `claimed` narrows each scrubber to the kinds
    it claims, as `kind_scope.restrict_results_to_claimed` does. Story corpora have no span evaluation and pass
    through untouched.
    """
    from . import kind_scope

    if kinds is None:
        return list(results)
    restricted: list[Mapping[str, object]] = []
    for result in results:
        scope = (
            kind_scope.claimed_scope(str(result["scrubber"]), kinds) if claimed else frozenset(kinds)
        )
        halves = {
            split: {
                "record_eval": half["record_eval"],  # type: ignore[index]
                "span_eval": (
                    kind_scope.restrict_span_eval(half["span_eval"], scope)  # type: ignore[index,arg-type]
                    if half.get("span_eval") is not None  # type: ignore[union-attr]
                    else None
                ),
            }
            for split, half in result[SPLITS_KEY].items()  # type: ignore[union-attr]
        }
        restricted.append({**result, SPLITS_KEY: halves, kind_scope.KINDS_KEY: sorted(scope)})
    return restricted


def split_result(result: Mapping[str, object], split: str) -> dict[str, object]:
    """One sweep result projected onto one split: the file's identity plus that split's evals, flat.

    The frames of `eval` read `record_eval` / `span_eval` off the top level, so this is what they are handed.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    halves = result[SPLITS_KEY]
    return {
        **{key: value for key, value in result.items() if key != SPLITS_KEY},
        SPLIT_KEY: split,
        **halves[split],  # type: ignore[index]
    }


def split_results(results: Iterable[Mapping[str, object]], splits: Collection[str] = SPLITS) -> list[dict[str, object]]:
    """Every (result, split) pair as a flat result, in split order within each result."""
    return [split_result(result, split) for result in results for split in SPLITS if split in splits]


def _totals(per_type: Mapping[str, Mapping[str, int]], field: str) -> int:
    return sum(int(stats.get(field, 0)) for stats in per_type.values())


def corpus_row(result: Mapping[str, object]) -> dict[str, object]:
    """One story-corpus sweep result as a row, in the vocabulary of `scrub_eval.ipynb`'s file table.

    ``recall`` and ``precision`` are filled with the corpus analogues -- the removal rate (ground-truth values the
    gate removed, ``1 - full leaks / values``) and the mask precision (masks over a ground-truth value) -- so that a
    corpus row plots and tabulates next to a benchmark row. ``interior_fp_rate`` is the over-masking counterpart:
    the share of the story's PII-free chunks the gate damaged.
    """
    record_eval = result["record_eval"]
    per_type = record_eval["per_type"]  # type: ignore[index]
    verdicts = record_eval["mask_verdicts"]  # type: ignore[index]
    values = _totals(per_type, "n")
    full_leaks = _totals(per_type, "full_leak")
    tp = sum(int(counts.get("tp", 0)) for counts in verdicts.values())  # type: ignore[union-attr]
    fp = sum(int(counts.get("fp", 0)) for counts in verdicts.values())  # type: ignore[union-attr]
    masks = sum(int(count) for count in record_eval["mask_counts"].values())  # type: ignore[index,union-attr]
    recall = _ratio(values - full_leaks, values)
    precision = _ratio(tp, tp + fp)
    return {
        "records": record_eval["records"],  # type: ignore[index]
        "gt_values": values,
        "full_leaks": full_leaks,
        "partial_leaks": _totals(per_type, "partial_leak"),
        "recall": recall,
        "precision": precision,
        "precision_source": PRECISION_FROM_MASKS if tp + fp else None,
        "f1": _ratio(2 * precision * recall, precision + recall)
        if not (math.isnan(precision) or math.isnan(recall))
        else math.nan,
        "tp": tp,
        "fp": fp,
        "ignored": sum(int(counts.get("ignored", 0)) for counts in verdicts.values()),  # type: ignore[union-attr]
        "n_masks": masks,
        "pct_records_fully_clean": _ratio(
            record_eval["fully_clean_records"], record_eval["records_with_gt"]  # type: ignore[index]
        ),
        "interior_fp_rate": _ratio(record_eval["damaged_chunks"], record_eval["clean_chunks"]),  # type: ignore[index]
        "mean_len_ratio": record_eval["mean_len_ratio"],  # type: ignore[index]
        "missing_profiles": record_eval["missing_profiles"],  # type: ignore[index]
    }


def corpus_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """One row per (story corpus file, threshold), keyed like `eval.file_frame` and carrying `corpus_row`."""
    rows = []
    for result in results:
        rows.append(
            {
                **{key: result[key] for key in ("benchmark", "dataset", "data_type", "scrubber")},
                "base_scrubber": base_scrubber(str(result["scrubber"])),
                "threshold": presidio_threshold(str(result["scrubber"])),
                "rewrite": is_rewrite_scrubber(str(result["scrubber"])),
                **corpus_row(result),
                "file": result["file"],
            }
        )
    return pd.DataFrame(rows)


def sweep_frame(
    results: Iterable[Mapping[str, object]], splits: Collection[str] = SPLITS, *, mode: str = STRICT
) -> pd.DataFrame:
    """One row per (file, threshold, split), from `eval.file_frame` for the benchmarks and `corpus_frame` for the stories.

    A benchmark row's precision comes from the masks (`precision_source` ``masks``) and its recall from the aligned
    track, so rows at different thresholds of one file are comparable with each other and with the ``radar_redact``
    rows of `eval.file_frame`, not with the ledger-based rows of the rewrite. `mode` (`eval.MODES`) picks the
    reading behind `recall` / `precision` / `f1`; in the strict default a gated run that swallows the word after a
    value is a false positive, so the thresholds the calibration picks rank on containment. A story row's `recall` /
    `precision` are the corpus analogues `corpus_row` documents; `family` says which is which. Pass `splits` to keep
    only one half -- `(EVAL_SPLIT,)` is what a headline table reads.
    """
    flat = split_results(results, splits)
    benchmarks = [r for r in flat if r.get("family", BENCHMARK_FAMILY) == BENCHMARK_FAMILY]
    corpora = [r for r in flat if r.get("family") == CORPUS_FAMILY]
    frames = [frame for frame in (file_frame(benchmarks, mode=mode), corpus_frame(corpora)) if not frame.empty]
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    ordered = [*benchmarks, *corpora]
    frame["family"] = [str(result.get("family", BENCHMARK_FAMILY)) for result in ordered]
    frame[SPLIT_KEY] = [str(result[SPLIT_KEY]) for result in ordered]
    frame[THRESHOLD_KEY] = [float(result[THRESHOLD_KEY]) for result in ordered]  # type: ignore[arg-type]
    frame[SCORE_THRESHOLD_KEY] = [score_threshold(t) for t in frame[THRESHOLD_KEY]]
    frame[ROWS_WITHOUT_GATE_KEY] = [int(result.get(ROWS_WITHOUT_GATE_KEY, 0)) for result in ordered]  # type: ignore[arg-type]
    return frame


GROUP_KEYS: tuple[str, ...] = ("benchmark", "scrubber")


def _pick(group: pd.DataFrame, metric: str) -> pd.Series | None:
    """The row of `group` with the highest `metric`, ties going to the lower threshold; None when all are NaN."""
    judged = group.dropna(subset=[metric])
    if judged.empty:
        return None
    ordered = judged.sort_values(THRESHOLD_KEY)
    return ordered.loc[ordered[metric].idxmax()]


def _at(group: pd.DataFrame, copy_thr: float, column: str) -> float:
    row = group.loc[group[THRESHOLD_KEY] == copy_thr, column]
    return row.iloc[0] if len(row) else math.nan


def best_threshold_frame(
    frame: pd.DataFrame,
    *,
    metric: str = "f1",
    default: float = DEFAULT_COPY_THRESHOLD,
    by: Sequence[str] = GROUP_KEYS,
) -> pd.DataFrame:
    """Per group: the threshold with the best ``metric`` on the rows given, and the metric at ``default``.

    Whatever splits `frame` holds are pooled, so pass one split's rows (`sweep_frame(results, (EVAL_SPLIT,))`) to
    read an oracle for that split. Groups whose metric is NaN everywhere (the single-person benchmarks after
    `eval.blank_precision`) are left out.
    """
    rows = []
    for keys, group in frame.groupby(list(by), sort=False):
        best = _pick(group, metric)
        if best is None:
            continue
        rows.append(
            {
                **dict(zip(by, keys if isinstance(keys, tuple) else (keys,))),
                "best_copy_threshold": best[THRESHOLD_KEY],
                f"best_{metric}": best[metric],
                "recall_at_best": best["recall"],
                "precision_at_best": best["precision"],
                f"{metric}_at_default": _at(group, default, metric),
                "default_copy_threshold": default,
            }
        )
    return pd.DataFrame(rows)


SOTA_METRICS: tuple[str, ...] = ("recall", "precision", "f1")


def sota_frame(
    frame: pd.DataFrame,
    *,
    by: Sequence[str] = ("benchmark",),
    exclude: Collection[str] = (),
    metrics: Sequence[str] = SOTA_METRICS,
) -> pd.DataFrame:
    """The best each metric reaches over the scrubbers of `frame`: one row per (group, metric).

    The bar a swept curve is read against. `frame` is a plain file table -- `eval.file_frame` for the benchmarks,
    `scrub_eval.ipynb`'s leak table for the story corpora -- with every scrubber at the threshold it ran with, and
    `exclude` drops the ones being swept so that the bar is the best of the *other* systems. Columns: the `by`
    keys, `metric`, its best `value` and the `scrubber` that reached it. A metric that is NaN throughout a group is
    left out, which is what precision and F1 are on the single-person benchmarks after `eval.blank_precision`.
    """
    kept = frame.loc[~frame["scrubber"].isin(frozenset(exclude))]
    rows = []
    for keys, group in kept.groupby(list(by), sort=False):
        for metric in metrics:
            judged = group.dropna(subset=[metric]) if metric in group.columns else group.iloc[:0]
            if judged.empty:
                continue
            best = judged.loc[judged[metric].idxmax()]
            rows.append(
                {
                    **dict(zip(by, keys if isinstance(keys, tuple) else (keys,))),
                    "metric": metric,
                    "value": float(best[metric]),
                    "scrubber": str(best["scrubber"]),
                }
            )
    return pd.DataFrame(rows)


def calibrated_frame(
    frame: pd.DataFrame,
    *,
    metric: str = "f1",
    default: float = DEFAULT_COPY_THRESHOLD,
    by: Sequence[str] = GROUP_KEYS,
) -> pd.DataFrame:
    """The held-out protocol per group: choose the threshold on the calibration split, report the evaluation split.

    Columns: `calibrated_copy_threshold` (the argmax of `metric` on the tenth held out), the evaluation split's
    `recall` / `precision` / `metric` **at that threshold**, the same metric at the run's `default`, and the
    evaluation split's own best as `oracle_*` -- the ceiling the calibrated choice is measured against, not a
    number to report on its own. `gap_vs_oracle` is how much the calibration cost, and `records_*` say how many
    documents each half held. A group missing either split, or whose metric is NaN on the calibration split, is
    left out.
    """
    rows = []
    for keys, group in frame.groupby(list(by), sort=False):
        calibration = group.loc[group[SPLIT_KEY] == CALIBRATION_SPLIT]
        evaluation = group.loc[group[SPLIT_KEY] == EVAL_SPLIT]
        chosen = _pick(calibration, metric)
        if chosen is None or evaluation.empty:
            continue
        copy_thr = chosen[THRESHOLD_KEY]
        oracle = _pick(evaluation, metric)
        calibrated_metric = _at(evaluation, copy_thr, metric)
        rows.append(
            {
                **dict(zip(by, keys if isinstance(keys, tuple) else (keys,))),
                "calibrated_copy_threshold": copy_thr,
                f"calibration_{metric}": chosen[metric],
                "recall": _at(evaluation, copy_thr, "recall"),
                "precision": _at(evaluation, copy_thr, "precision"),
                metric: calibrated_metric,
                f"{metric}_at_default": _at(evaluation, default, metric),
                "oracle_copy_threshold": math.nan if oracle is None else oracle[THRESHOLD_KEY],
                f"oracle_{metric}": math.nan if oracle is None else oracle[metric],
                "gap_vs_oracle": math.nan if oracle is None else oracle[metric] - calibrated_metric,
                "default_copy_threshold": default,
                "records_calibration": _at(calibration, copy_thr, "records"),
                "records_eval": _at(evaluation, copy_thr, "records"),
            }
        )
    return pd.DataFrame(rows)


CALIBRATED_THRESHOLD_KEY = "calibrated_copy_threshold"
# What a substituted result keeps from the evaluation it replaces: the rewrite sub-results describe the text the
# run actually wrote, which exists only at the run's own threshold and cannot be re-derived from the gate.
CARRIED_SPAN_KEYS: tuple[str, ...] = ("radar",)


def calibrated_thresholds(calibrated: pd.DataFrame, *, by: Sequence[str] = GROUP_KEYS) -> dict[tuple[str, ...], float]:
    """`{(benchmark, scrubber): threshold}` from a `calibrated_frame`, for `substitute_calibrated`."""
    return {
        tuple(str(row[key]) for key in by): float(row[CALIBRATED_THRESHOLD_KEY])
        for _, row in calibrated.iterrows()
    }


def substitute_calibrated(
    results: Iterable[Mapping[str, object]],
    sweep_results: Iterable[Mapping[str, object]],
    thresholds: Mapping[tuple[str, ...], float],
    *,
    by: Sequence[str] = GROUP_KEYS,
    carry: Sequence[str] = CARRIED_SPAN_KEYS,
) -> list[Mapping[str, object]]:
    """`results` with each calibrated file replaced by its evaluation-split sweep result at that threshold.

    This is how a table downstream reports PII-RADAR at the threshold the held-out tenth chose rather than at the one
    the run used: the detections become the gate's at that threshold (recall on the aligned track, precision from
    the masks) on the nine tenths that did not choose it. What cannot move with the threshold is the rewrite -- the
    surrogates the model decoded belong to the spans its own gate cut -- so the sub-results named in `carry` are
    copied over from the evaluation being replaced and still describe the run's own threshold. A file with no
    calibrated threshold, or whose sweep lacks it, is handed back untouched.
    """
    by_key: dict[tuple[str, ...], dict[str, Mapping[str, object]]] = {}
    for result in sweep_results:
        key = tuple(str(result[field]) for field in by)
        by_key.setdefault(key, {})[threshold_key(float(result[THRESHOLD_KEY]))] = result  # type: ignore[arg-type]
    substituted: list[Mapping[str, object]] = []
    for result in results:
        key = tuple(str(result[field]) for field in by)
        copy_thr = thresholds.get(key)
        chosen = by_key.get(key, {}).get(threshold_key(copy_thr)) if copy_thr is not None else None
        if chosen is None:
            substituted.append(result)
            continue
        flat = split_result(chosen, EVAL_SPLIT)
        span_eval = dict(flat["span_eval"] or {})  # type: ignore[arg-type]
        original = result.get("span_eval") or {}
        for name in carry:
            if original.get(name) is not None:  # type: ignore[union-attr]
                span_eval[name] = original[name]  # type: ignore[index]
        substituted.append({**flat, "span_eval": span_eval, CALIBRATED_THRESHOLD_KEY: copy_thr})
    return substituted


def label_recall_sweep_frame(
    results: Iterable[Mapping[str, object]],
    track: str = ALIGNED_TRACK,
    splits: Collection[str] = (EVAL_SPLIT,),
) -> pd.DataFrame:
    """`eval.label_recall_frame` per benchmark result, tagged with its ``copy_threshold`` and split.

    One row per (file, threshold, split, gold label), the evaluation split alone by default; story corpora have no
    gold spans and are skipped (their per-type numbers are `type_sweep_frame`'s).
    """
    frames = []
    for result in split_results(results, splits):
        if result.get("span_eval") is None:
            continue
        frame = label_recall_frame([result], track)
        if not frame.empty:
            frames.append(
                frame.assign(
                    **{THRESHOLD_KEY: float(result[THRESHOLD_KEY]), SPLIT_KEY: str(result[SPLIT_KEY])}  # type: ignore[arg-type]
                )
            )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def type_sweep_frame(
    results: Iterable[Mapping[str, object]], splits: Collection[str] = (EVAL_SPLIT,)
) -> pd.DataFrame:
    """Per-PII-type removal rate of the story corpora: one row per (file, threshold, split, type).

    The corpus counterpart of `label_recall_sweep_frame`, the evaluation split alone by default: `n` ground-truth
    values of that type, how many leaked whole, and `recall` = the share the gate removed. Benchmarks are skipped.
    """
    rows = []
    for result in split_results(results, splits):
        if result.get("family") != CORPUS_FAMILY:
            continue
        for pii_type, stats in result["record_eval"]["per_type"].items():  # type: ignore[index,union-attr]
            n = int(stats.get("n", 0))
            full_leak = int(stats.get("full_leak", 0))
            rows.append(
                {
                    **{key: result[key] for key in ("benchmark", "dataset", "data_type", "scrubber")},
                    THRESHOLD_KEY: float(result[THRESHOLD_KEY]),  # type: ignore[arg-type]
                    SPLIT_KEY: str(result[SPLIT_KEY]),
                    "label": str(pii_type),
                    "n": n,
                    "full_leaks": full_leak,
                    "partial_leaks": int(stats.get("partial_leak", 0)),
                    "recall": _ratio(n - full_leak, n),
                }
            )
    return pd.DataFrame(rows)
