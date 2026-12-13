"""What every scrub run cost, recovered from `outputs/logs/detection_bench/scrub/*.log` (and any `--metrics-csv`
telemetry).

    uv run python -m src.detection_bench.commands.scrub_cost_report
    uv run python -m src.detection_bench.commands.scrub_cost_report --out-dir outputs/detection_bench/scrub_cost \
        --usd-per-gpu-hour 0.60

Writes `runs.csv` (one row per scrub invocation: wall time, throughput, GPU-hours) and `summary.csv`
(per detector and device), and prints the summary. Timings come from the tqdm bar, so they cover the
scrub loop only — model load and the JSON write are outside it.
"""

from __future__ import annotations

from pathlib import Path

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.common.paths import OUTPUTS_DIR
from src.detection_bench.pii_detect.metering import METRICS_CSV_COLUMNS
from src.detection_bench.scrub_cost.logs import STATUS_FINISHED, STATUS_SKIPPED, iter_log_paths, parse_logs
from src.detection_bench.scrub_cost.report import (
    RUN_COLUMNS,
    SUMMARY_COLUMNS,
    collapse_worker_shards,
    costed_runs,
    dedupe_runs,
    format_table,
    load_metrics_rows,
    run_row,
    summarize,
    write_csv,
)

app = typer.Typer(add_completion=False)

DEFAULT_LOGS_DIR = Path("outputs/logs/detection_bench/scrub")
DEFAULT_METRICS_DIR = OUTPUTS_DIR / "scrub_metrics"
DEFAULT_OUT_DIR = OUTPUTS_DIR / "scrub_cost"
PRINTED_SUMMARY_COLUMNS = (
    "detector",
    "device",
    "n_runs",
    "samples",
    "wall_h",
    "gpu_h",
    "median_samples_per_s",
    "median_seconds_per_sample",
)


@app.command()
def main(
    logs_dir: Path = typer.Option(DEFAULT_LOGS_DIR, "--logs-dir", help="Directory of slurm scrub logs."),
    pattern: str = typer.Option("*.log", help="Glob for the log files inside --logs-dir."),
    metrics_dir: Path = typer.Option(
        DEFAULT_METRICS_DIR, "--metrics-dir", help="Per-job telemetry CSVs from run_scrub --metrics-csv."
    ),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, "--out-dir", help="Where runs.csv / summary.csv go."),
    keep_duplicates: bool = typer.Option(
        False, "--keep-duplicates", help="Keep every attempt per output file instead of the furthest one."
    ),
    keep_partial: bool = typer.Option(
        True, "--keep-partial/--finished-only", help="Include runs that were cancelled or died mid-scrub."
    ),
    by_cache_key: bool = typer.Option(
        False, "--by-cache-key", help="Split each detector by the model it ran (pre/post privacy_filter rewrite)."
    ),
    usd_per_gpu_hour: float = typer.Option(0.0, "--usd-per-gpu-hour", help="Optional GPU price, adds a usd column."),
) -> None:
    """Parse the scrub logs into per-run and per-detector cost tables."""
    log_paths = iter_log_paths(logs_dir, pattern)
    if not log_paths:
        raise typer.BadParameter(f"no logs matching {pattern!r} under {logs_dir}")

    all_runs = list(parse_logs(log_paths))
    runs = collapse_worker_shards(costed_runs(all_runs))
    if not keep_duplicates:
        runs = dedupe_runs(runs)
    if not keep_partial:
        runs = [run for run in runs if run.status == STATUS_FINISHED]
    runs.sort(key=lambda run: (run.detector, run.output_path))

    run_rows = [run_row(run) for run in runs]
    summary_rows = summarize(runs, by_cache_key=by_cache_key)
    run_columns = list(RUN_COLUMNS)
    summary_columns = [column for column in SUMMARY_COLUMNS if by_cache_key or column != "cache_key"]
    printed_columns = list(PRINTED_SUMMARY_COLUMNS)
    if by_cache_key:
        printed_columns.insert(1, "cache_key")
    if usd_per_gpu_hour > 0:
        for row in run_rows:
            row["usd"] = round(float(row["gpu_hours"]) * usd_per_gpu_hour, 2)
        for row in summary_rows:
            row["usd"] = round(float(row["gpu_h"]) * usd_per_gpu_hour, 2)
        run_columns.append("usd")
        summary_columns.append("usd")
        printed_columns.append("usd")

    write_csv(out_dir / "runs.csv", run_columns, run_rows)
    write_csv(out_dir / "summary.csv", summary_columns, summary_rows)

    metrics_paths = sorted(metrics_dir.glob("*.csv")) if metrics_dir.exists() else []
    metrics_rows = load_metrics_rows(metrics_paths)
    if metrics_rows:
        write_csv(out_dir / "metrics.csv", METRICS_CSV_COLUMNS, metrics_rows)

    skipped = sum(run.status == STATUS_SKIPPED for run in all_runs)
    typer.echo(format_table(printed_columns, summary_rows))
    typer.echo("")
    typer.echo(
        f"{len(runs):,} runs from {len(log_paths):,} logs ({skipped:,} skip: no-ops ignored)"
        f" -> {out_dir}/runs.csv, {out_dir}/summary.csv"
    )
    typer.echo(
        f"telemetry: {len(metrics_rows):,} rows from {len(metrics_paths):,} files in {metrics_dir}"
        + (f" -> {out_dir}/metrics.csv" if metrics_rows else " (none yet)")
    )
    typer.echo("GPU-hours count one card per run; the privacy_filter worker logs share one GPU per job.")


if __name__ == "__main__":
    app()
