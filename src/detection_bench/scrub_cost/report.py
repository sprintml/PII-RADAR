"""Turn parsed scrub runs into the per-run and per-detector cost tables, and merge in live telemetry.

Two sources feed the same report: `logs.parse_log` reconstructs what past runs cost from their slurm
logs, and `pii_detect.metering` writes exact wall/CPU/GPU rows for runs that pass `--metrics-csv`. The
log route covers everything but sees only the map loop; the telemetry route adds GPU utilization and
memory, which no log carries.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import median

from .logs import COSTED_STATUSES, STATUS_FINISHED, ScrubRun

RUN_COLUMNS = (
    "detector",
    "device",
    "gpu_name",
    "status",
    "output_path",
    "input_path",
    "n_done",
    "n_total",
    "elapsed_s",
    "elapsed_h",
    "samples_per_s",
    "seconds_per_sample",
    "projected_wall_h",
    "gpu_hours",
    "cpu_core_hours",
    "batch_size",
    "num_proc",
    "workers",
    "host",
    "job_id",
    "task_id",
    "cache_key",
    "log_path",
)
SUMMARY_COLUMNS = (
    "detector",
    "cache_key",
    "device",
    "n_runs",
    "n_finished",
    "samples",
    "wall_h",
    "gpu_h",
    "cpu_core_h",
    "median_samples_per_s",
    "median_seconds_per_sample",
    "slowest_seconds_per_sample",
    "fastest_seconds_per_sample",
)


def _round(value: float | None, digits: int) -> float | str:
    return round(value, digits) if value is not None else ""


def run_row(run: ScrubRun) -> dict[str, object]:
    """One `RUN_COLUMNS` row for a single scrub run."""
    projected = run.projected_wall_s
    return {
        "detector": run.detector,
        "device": run.device,
        "gpu_name": run.gpu_name,
        "status": run.status,
        "output_path": run.output_path,
        "input_path": run.input_path,
        "n_done": run.n_done,
        "n_total": run.n_total,
        "elapsed_s": round(run.elapsed_s, 1),
        "elapsed_h": round(run.elapsed_s / 3600, 3),
        "samples_per_s": _round(run.samples_per_s, 3),
        "seconds_per_sample": _round(run.seconds_per_sample, 4),
        "projected_wall_h": _round(projected / 3600 if projected else None, 3),
        "gpu_hours": round(run.gpu_hours, 3),
        "cpu_core_hours": round(run.cpu_hours, 3),
        "batch_size": run.batch_size if run.batch_size is not None else "",
        "num_proc": run.num_proc if run.num_proc is not None else "",
        "workers": run.workers if run.workers is not None else "",
        "host": run.host,
        "job_id": run.job_id,
        "task_id": run.task_id,
        "cache_key": run.cache_key,
        "log_path": run.log_path,
    }


def costed_runs(runs: Iterable[ScrubRun]) -> list[ScrubRun]:
    """Runs that actually spent time: everything but the `skip: … already exists` no-ops."""
    return [run for run in runs if run.status in COSTED_STATUSES and run.elapsed_s > 0]


def collapse_worker_shards(runs: Iterable[ScrubRun]) -> list[ScrubRun]:
    """Fold the per-worker shard runs of one job back into the single run they really were.

    `run_scrub_privacy_filter_parallel.sbatch` starts several sharded processes on ONE GPU and logs each
    to its own file. Summing them would multiply the card's hours by the worker count, so the shards of a
    job become one run: rows added up, wall time the longest shard, which is what the GPU was busy for.
    """
    shards_by_job: dict[tuple[str, str, str, str], list[ScrubRun]] = defaultdict(list)
    collapsed: list[ScrubRun] = []
    for run in runs:
        if run.worker_index is None:
            collapsed.append(run)
        else:
            shards_by_job[(run.job_id, run.task_id, run.detector, run.tag)].append(run)

    for shards in shards_by_job.values():
        longest = max(shards, key=lambda run: run.elapsed_s)
        collapsed.append(
            replace(
                longest,
                n_done=sum(run.n_done for run in shards),
                n_total=sum(run.n_total for run in shards),
                workers=len(shards),
                worker_index=None,
                status=STATUS_FINISHED if all(run.status == STATUS_FINISHED for run in shards) else longest.status,
                log_path=str(Path(longest.log_path).parent / f"{longest.tag}_w*.log"),
            )
        )
    return collapsed


def dedupe_runs(runs: Iterable[ScrubRun]) -> list[ScrubRun]:
    """One run per output file: requeues and restarts re-scrub the same target, so keep the furthest.

    A finished run always beats a partial one; among equals the one that processed more rows wins.
    Runs with no recoverable output path are all kept — they cannot be matched against each other.
    """
    best_by_output: dict[tuple[str, str], ScrubRun] = {}
    unkeyed: list[ScrubRun] = []
    for run in runs:
        if not run.output_path:
            unkeyed.append(run)
            continue
        key = (run.detector, run.output_path)
        current = best_by_output.get(key)
        rank = (run.status == STATUS_FINISHED, run.n_done)
        if current is None or rank > (current.status == STATUS_FINISHED, current.n_done):
            best_by_output[key] = run
    return [*best_by_output.values(), *unkeyed]


def summarize(runs: Sequence[ScrubRun], *, by_cache_key: bool = False) -> list[dict[str, object]]:
    """Per (detector, device) cost totals, ordered by GPU-hours then wall time.

    `by_cache_key` splits a detector by the model it ran, which the rewritten privacy_filter needs: its
    pre-Viterbi runs (`openai/privacy-filter`) were 20× faster than the `opf-viterbi` ones that replaced
    them, and one median over both describes neither.
    """
    runs_by_group: dict[tuple[str, str, str], list[ScrubRun]] = defaultdict(list)
    for run in runs:
        runs_by_group[(run.detector, run.cache_key if by_cache_key else "", run.device)].append(run)

    rows = []
    for (detector, cache_key, device), group in runs_by_group.items():
        rates = [run.samples_per_s for run in group if run.samples_per_s]
        per_sample = [run.seconds_per_sample for run in group if run.seconds_per_sample]
        rows.append(
            {
                "detector": detector,
                "cache_key": cache_key,
                "device": device,
                "n_runs": len(group),
                "n_finished": sum(run.status == STATUS_FINISHED for run in group),
                "samples": sum(run.n_done for run in group),
                "wall_h": round(sum(run.elapsed_s for run in group) / 3600, 2),
                "gpu_h": round(sum(run.gpu_hours for run in group), 2),
                "cpu_core_h": round(sum(run.cpu_hours for run in group), 2),
                "median_samples_per_s": _round(median(rates) if rates else None, 3),
                "median_seconds_per_sample": _round(median(per_sample) if per_sample else None, 4),
                "slowest_seconds_per_sample": _round(max(per_sample) if per_sample else None, 4),
                "fastest_seconds_per_sample": _round(min(per_sample) if per_sample else None, 4),
            }
        )
    rows.sort(key=lambda row: (row["gpu_h"], row["wall_h"]), reverse=True)
    return rows


def load_metrics_rows(paths: Iterable[Path]) -> list[dict[str, str]]:
    """Rows from the telemetry CSVs written by `run_scrub --metrics-csv`, newest file last."""
    rows: list[dict[str, str]] = []
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as handle:
            rows.extend(dict(row) for row in csv.DictReader(handle))
    return rows


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    """Write `rows` restricted to `columns`, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def format_table(columns: Sequence[str], rows: Sequence[Mapping[str, object]]) -> str:
    """A fixed-width table for terminal output."""
    header = [str(column) for column in columns]
    body = [[str(row.get(column, "")) for column in columns] for row in rows]
    widths = [max(len(cell) for cell in column) for column in zip(header, *body)] if body else [len(c) for c in header]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(header, widths)),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend("  ".join(cell.ljust(width) for cell, width in zip(cells, widths)) for cells in body)
    return "\n".join(lines)
