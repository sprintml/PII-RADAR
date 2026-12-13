"""Re-apply PII-RADAR's copy threshold to the gate it recorded, and score every threshold without the model.

A PII-RADAR run writes its gate to ``radar_copy_probabilities``: per document the ``[start, end, p]`` triples of every
token under ``STORED_COPY_PROBABILITY_CEILING`` (`pii_detect.radar.sparse_gate`). The gate does not depend on the
threshold, so the spans the run would have gated at any threshold up to the ceiling follow from the column alone. The
rewrite does not (the CTC decode depends on where the gate cut), so this module scores the gate only, the way a masker
is scored: every gated run becomes one ``[MASKED_PII]`` span and the usual accumulators judge it.

Two families of scrubbed files are swept. A **benchmark** file carries gold spans and is scored as
`eval.evaluate_benchmark_file` scores a masker. A **story corpus** file (``scrubbed/{external,ours,mock,random_split}``)
has a ``user_id`` profile as ground truth, so only the leak metrics run there (``span_eval`` is None) and template
duplicates are dropped as `leak_metrics.evaluate_scrubbed_file` drops them.

Every file is cut into a **calibration** tenth and an **evaluation** rest by a hash of each record's id, so the same
document lands in the same half for every scrubber and rerun; `calibrated_frame` picks the threshold on the first and
reports it on the second. One pass over a file feeds the whole grid, cached as
``<benchmark>.<scrubber>.copy_thresholds.json`` beside the eval caches (story corpora:
``<dir>.<split>.<scrubber>.copy_thresholds.json`` under ``eval/story_copy_thresholds``).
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
from ..common.paths import BENCHMARK_EVAL_DIR, EVAL_DIR, SCRUBBED_DIR, split_scrubbed_stem
from ..common.scrubber_names import base_scrubber, is_rewrite_scrubber, presidio_threshold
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
from .eval import EVAL_VERSION, PRECISION_FROM_MASKS, STRICT, SpanAccumulator, _ratio, file_frame, source_stamp
from .gold_anchor import anchor_record_spans
from .registry import EVAL_BENCHMARK_NAMES, classify_benchmark_dir

logger = logging.getLogger(__name__)

# Every tenth, then the corner where the gate has all but stopped copying; the last point is the storage ceiling.
COPY_THRESHOLDS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.995, 0.999)
DEFAULT_COPY_THRESHOLD = 0.5
# Bump when the gating, the record rewrite or the result shape changes; another version is recomputed. 10 follows
# `eval`'s EVAL_VERSION 16 (`char_full`).
SWEEP_VERSION = 10
SWEEP_SUFFIX = ".copy_thresholds.json"
RESULTS_KEY = "result_by_threshold"
THRESHOLD_KEY = "copy_threshold"
SCORE_THRESHOLD_KEY = "score_threshold"
ROWS_WITHOUT_GATE_KEY = "rows_without_gate"
# The header (versions, universe, source stamp, thresholds) precedes the results in the cache file; 64 KB covers it.
CACHE_HEADER_BYTES = 1 << 16
# The run's own rendering of the gate would route the record through the rewriter accounting.
DROPPED_COLUMNS = frozenset({REPLACEMENTS_COLUMN, PROFILES_COLUMN, COPY_PROBABILITIES_COLUMN})
GateTriple = tuple[int, int, float]

CALIBRATION_SPLIT = "calibration"
EVAL_SPLIT = "eval"
SPLITS: tuple[str, ...] = (CALIBRATION_SPLIT, EVAL_SPLIT)
SPLIT_KEY = "split"
SPLITS_KEY = "by_split"
HELDOUT_FRACTION = 0.1
SPLIT_BUCKETS = 1000

BENCHMARK_FAMILY = "benchmark"
CORPUS_FAMILY = "corpus"
CORPUS_DIRS: tuple[str, ...] = ("external", "ours", "mock", "random_split")
STORY_SWEEP_DIR = EVAL_DIR / "story_copy_thresholds"
GROUP_KEYS: tuple[str, ...] = ("benchmark", "scrubber")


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
    text: str, gate: Sequence[GateTriple], copy_thr: float, *, detector_name: str = "radar"
) -> list[PIIDetection]:
    """One untyped detection per run of stored tokens under ``copy_thr``, in character coordinates.

    Mirrors `pii_detect.radar.redact_detections` on the sparse column: consecutive gated tokens form one run when the
    next one starts at or before the previous one's end, the run is trimmed to its non-blank core and dropped when
    nothing is left, and its score is the run's edit confidence ``1 - min P(copy)``.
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


def gated_record(record: Mapping[str, object], copy_thr: float, gate: Sequence[GateTriple]) -> dict:
    """The record as a masker would have written it at ``copy_thr``: gated runs masked, the run's own rendering gone."""
    text = str(record.get("text") or "")
    masked = mask_text_with_detections(text, gated_detections(text, gate, copy_thr))
    return {**{key: value for key, value in record.items() if key not in DROPPED_COLUMNS}, "scrubbed_text": masked}


def has_gate(path: Path) -> bool:
    """Whether a scrubbed file carries the gate column, judged from its first record."""
    for record in read_jsonl(path):
        return COPY_PROBABILITIES_COLUMN in record
    return False


def record_key(record: Mapping[str, object], index: int) -> str:
    """The identity a record is split on: its own id where it has one, else its position in the file."""
    for field in ("sample_id", "user_id"):
        value = record.get(field)
        if value not in (None, ""):
            return str(value)
    return str(index)


def record_split(record: Mapping[str, object], index: int) -> str:
    """Which half a record belongs to, from a stable hash of `record_key` (not the per-process salted `hash()`)."""
    digest = hashlib.blake2b(record_key(record, index).encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % SPLIT_BUCKETS
    return CALIBRATION_SPLIT if bucket < round(HELDOUT_FRACTION * SPLIT_BUCKETS) else EVAL_SPLIT


def classify_file(path: Path) -> tuple[str, str, str, str]:
    """``(family, benchmark, dataset, data_type)`` of a scrubbed file; a story's split stands in for the benchmark."""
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


def sweep_file(path: Path, thresholds: Sequence[float] = COPY_THRESHOLDS) -> dict[str, dict]:
    """The masker-style evaluation of one scrubbed file at every threshold and on both splits, from a single pass.

    Keyed by `threshold_key`; each value carries the file's identity, ``copy_threshold``, ``rows_without_gate`` (records
    without the column gate nothing) and ``by_split``, an `eval.evaluate_benchmark_file`-shaped ``record_eval`` /
    ``span_eval`` pair per split.
    """
    path = Path(path)
    family, benchmark, dataset, data_type = classify_file(path)
    _, scrubber = split_scrubbed_stem(path)
    grid = tuple(thresholds)
    is_benchmark = family == BENCHMARK_FAMILY
    # No examples (twelve copies would dwarf the counts), and no scrubber name for the span accumulator: the gated
    # record is a masker's output, which the rewriter accounting would misread.
    records = {split: {t: ScrubbedFileAccumulator(path, max_examples=0) for t in grid} for split in SPLITS}
    spans = {
        split: {t: SpanAccumulator(benchmark, scrubber=None, max_examples=0) for t in grid} for split in SPLITS
    } if is_benchmark else {}
    rows_without_gate = kept = 0
    for index, record in enumerate(read_jsonl(path) if is_benchmark else iter_deduplicated(path)):
        kept += 1
        if is_benchmark:
            record = anchor_record_spans(record, benchmark)
        if COPY_PROBABILITIES_COLUMN not in record:
            rows_without_gate += 1
        gate = parse_gate(record.get(COPY_PROBABILITIES_COLUMN))
        split = record_split(record, index)
        for copy_thr in grid:
            view = records[split][copy_thr].add(gated_record(record, copy_thr, gate))
            if view is not None and is_benchmark:
                spans[split][copy_thr].add(view)
    duplicates = 0 if is_benchmark else sum(1 for _ in read_jsonl(path)) - kept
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
            "heldout_fraction": HELDOUT_FRACTION,
            SPLITS_KEY: {
                split: {
                    "record_eval": records[split][copy_thr].result(
                        dataset=dataset,
                        data_type=data_type,
                        scrubber=scrubber,
                        file=str(path),
                        # The duplicates belong to the file; reported on one split so the halves sum to it.
                        duplicate_records=duplicates if split == EVAL_SPLIT else 0,
                    ),
                    "span_eval": spans[split][copy_thr].result() if is_benchmark else None,
                }
                for split in SPLITS
            },
        }
        for copy_thr in grid
    }


def sweepable_files(
    scrubbers: Collection[str] | None = None,
    *,
    families: Collection[str] = (BENCHMARK_FAMILY, CORPUS_FAMILY),
    scrubbed_dir: Path = SCRUBBED_DIR,
) -> list[Path]:
    """Every scrubbed file of the wanted families and scrubbers that actually carries the gate column.

    The story corpora's e-mail-obfuscation variants (`*_at`, `*_at_spaced`) are left out, as `scrub_eval.ipynb` does.
    """
    from .eval import benchmark_files

    paths: list[Path] = []
    if BENCHMARK_FAMILY in families:
        paths += benchmark_files(scrubbed_dir=scrubbed_dir)
    if CORPUS_FAMILY in families:
        paths += sorted(
            path
            for directory in CORPUS_DIRS
            for path in (scrubbed_dir / directory).glob("*.jsonl")
            if strip_email_variant_suffix(split_scrubbed_stem(path)[0]) == split_scrubbed_stem(path)[0]
        )
    return [
        path
        for path in paths
        if (scrubbers is None or split_scrubbed_stem(path)[1] in scrubbers) and has_gate(path)
    ]


# --- Cache -----------------------------------------------------------------------------------------------


def cache_path_for(scrubbed_path: Path, cache_dir: Path | None = None) -> Path:
    """The sweep cache of one scrubbed file; `cache_dir` None picks the directory of its family.

    A story corpus needs its split in the name, since one directory holds many of them.
    """
    scrubbed_path = Path(scrubbed_path)
    family, *_ = classify_file(scrubbed_path)
    split, scrubber = split_scrubbed_stem(scrubbed_path)
    directory = scrubbed_path.parent.name
    if family == BENCHMARK_FAMILY:
        stem, default_dir = f"{directory}.{scrubber}", BENCHMARK_EVAL_DIR
    else:
        stem, default_dir = f"{directory}.{split}.{scrubber}", STORY_SWEEP_DIR
    return (cache_dir if cache_dir is not None else default_dir) / f"{stem}{SWEEP_SUFFIX}"


def is_cached(
    scrubbed_path: Path, thresholds: Sequence[float] = COPY_THRESHOLDS, *, cache_dir: Path | None = None
) -> bool:
    """Whether a current sweep covering every requested threshold exists, judged from the cache header alone."""
    cache_path = cache_path_for(scrubbed_path, cache_dir)
    if not cache_path.exists():
        return False
    with open(cache_path, "rb") as handle:
        head = handle.read(CACHE_HEADER_BYTES).decode("utf-8", errors="ignore")
    cut = head.find(f', "{RESULTS_KEY}": ')
    if cut < 0:
        return False
    header = json.loads(head[:cut] + "}")
    return (
        header.get("sweep_version") == SWEEP_VERSION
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


def sweep_or_load_many(
    scrubbed_paths: Iterable[Path],
    *,
    workers: int,
    thresholds: Sequence[float] = COPY_THRESHOLDS,
    cache_dir: Path | None = None,
    force: bool = False,
) -> list[list[dict]]:
    """The cached sweep of every path, one result per threshold, in order; stale files are swept first.

    A recompute scores the requested thresholds and the standard grid (so the grid is always on disk). Each stale
    file's grid is dealt into as many chunks as the workers can share, so one large file (Nemotron's 100k documents)
    does not hold the run on one core, and the chunks are merged back into the one cache file.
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
    scrubbed_path: Path,
    grid: Sequence[float],
    results: Mapping[str, dict],
    stamp: Mapping[str, object],
    cache_dir: Path | None,
) -> dict[str, dict]:
    """Write the sweep cache of one file atomically; returns the results in their JSON form, as a cache hit would."""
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
    partial = cache_path.with_name(cache_path.name + ".partial")
    serialized = json.dumps(payload, ensure_ascii=False)
    partial.write_text(serialized, encoding="utf-8")
    os.replace(partial, cache_path)
    return json.loads(serialized)[RESULTS_KEY]


# --- DataFrames over many sweep results ------------------------------------------------------------------


def split_results(results: Iterable[Mapping[str, object]], splits: Collection[str] = SPLITS) -> list[dict[str, object]]:
    """Every (result, split) pair as a flat result: the file's identity plus that split's evals, as `eval` reads it."""
    return [
        {
            **{key: value for key, value in result.items() if key != SPLITS_KEY},
            SPLIT_KEY: split,
            **result[SPLITS_KEY][split],  # type: ignore[index]
        }
        for result in results
        for split in SPLITS
        if split in splits
    ]


def _totals(per_type: Mapping[str, Mapping[str, int]], field: str) -> int:
    return sum(int(stats.get(field, 0)) for stats in per_type.values())


def corpus_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """One row per (story corpus file, threshold), keyed like `eval.file_frame`, in `scrub_eval.ipynb`'s vocabulary.

    ``recall`` is the removal rate (``1 - full leaks / values``) and ``precision`` the mask precision (masks over a
    ground-truth value), so a corpus row plots next to a benchmark row; ``interior_fp_rate`` is the share of the
    story's PII-free chunks the gate damaged.
    """
    rows = []
    for result in results:
        record_eval = result["record_eval"]
        per_type = record_eval["per_type"]  # type: ignore[index]
        verdicts = record_eval["mask_verdicts"].values()  # type: ignore[index]
        values = _totals(per_type, "n")
        full_leaks = _totals(per_type, "full_leak")
        tp = sum(int(counts.get("tp", 0)) for counts in verdicts)
        fp = sum(int(counts.get("fp", 0)) for counts in verdicts)
        recall = _ratio(values - full_leaks, values)
        precision = _ratio(tp, tp + fp)
        scrubber = str(result["scrubber"])
        rows.append(
            {
                **{key: result[key] for key in ("benchmark", "dataset", "data_type", "scrubber")},
                "base_scrubber": base_scrubber(scrubber),
                "threshold": presidio_threshold(scrubber),
                "rewrite": is_rewrite_scrubber(scrubber),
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
                "ignored": sum(int(counts.get("ignored", 0)) for counts in verdicts),
                "n_masks": sum(int(count) for count in record_eval["mask_counts"].values()),  # type: ignore[index]
                "pct_records_fully_clean": _ratio(
                    record_eval["fully_clean_records"], record_eval["records_with_gt"]  # type: ignore[index]
                ),
                "interior_fp_rate": _ratio(record_eval["damaged_chunks"], record_eval["clean_chunks"]),  # type: ignore[index]
                "mean_len_ratio": record_eval["mean_len_ratio"],  # type: ignore[index]
                "missing_profiles": record_eval["missing_profiles"],  # type: ignore[index]
                "file": result["file"],
            }
        )
    return pd.DataFrame(rows)


def sweep_frame(
    results: Iterable[Mapping[str, object]], splits: Collection[str] = SPLITS, *, mode: str = STRICT
) -> pd.DataFrame:
    """One row per (file, threshold, split), from `eval.file_frame` for the benchmarks and `corpus_frame` for the stories.

    A benchmark row's precision comes from the masks and its recall from the aligned track, so the rows of one file
    compare with each other and with the ``radar_redact`` rows of `eval.file_frame`. `mode` (`eval.MODES`) picks the
    reading behind `recall` / `precision` / `f1`; `family` says which vocabulary a row speaks.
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


def calibrated_frame(
    frame: pd.DataFrame,
    *,
    metric: str = "f1",
    default: float = DEFAULT_COPY_THRESHOLD,
    by: Sequence[str] = GROUP_KEYS,
) -> pd.DataFrame:
    """The held-out protocol per group: choose the threshold on the calibration split, report the evaluation split.

    Columns: `calibrated_copy_threshold` (the argmax of `metric` on the calibration tenth), the evaluation split's
    `recall` / `precision` / `metric` at that threshold and at the run's `default`, and the evaluation split's own best
    as `oracle_*`, the ceiling the calibrated choice is measured against (`gap_vs_oracle`). A group missing either
    split, or whose metric is NaN on the calibration split, is left out.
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
