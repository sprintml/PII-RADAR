"""Warm the benchmark eval caches (and the calibration null) for a scrubber's freshly written outputs.

    python -m src.detection_bench.commands.warm_benchmark_eval --scrubber radar
    python -m src.detection_bench.commands.warm_benchmark_eval --scrubber radar --benchmark nemotron_test --workers 2

The notebooks (`benchmark_eval.ipynb`, `blind_mia_benchmarks.ipynb`) call the same `evaluate_or_load` and
`load_null`; running them here right after a scrub array means the notebooks open onto warm caches instead of
spending an hour re-scoring inside a kernel. Only complete files (every document written) are scored, and a file
whose cache already carries its current source stamp is a no-op. The copy-threshold sweep of the files that carry
PII-RADAR's gate column has its own entry point (`src/detection_bench/commands/sweep_copy_thresholds.py`), because it covers the story
corpora too.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.benchmarks import calibration
from src.detection_bench.benchmarks.eval import (
    benchmark_files,
    evaluate_or_load,
    file_frame,
    is_cached,
    is_complete,
)
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import BENCHMARK_EVAL_DIR, split_scrubbed_stem

app = typer.Typer(add_completion=False)


@app.command()
def main(
    scrubber: list[str] = typer.Option(..., "--scrubber", help="Scrubber tags to score (e.g. radar)."),
    benchmark: list[str] | None = typer.Option(None, "--benchmark", help="Benchmarks to score; default all."),
    workers: int = typer.Option(4, help="Parallel files."),
    skip_null: bool = typer.Option(False, help="Do not refresh the calibration null table afterwards."),
    # The cache check reads the eval version and the file's stamp, not whether the tag was a rewriter when it was
    # scored: a tag scored before it joined `REWRITE_SCRUBBERS` keeps a masker's result until it is forced.
    force: bool = typer.Option(False, help="Re-score every file, including those whose cache looks current."),
) -> None:
    """Score every complete scrubbed file of the given scrubbers and refresh the stranger-null calibration."""
    wanted = frozenset(scrubber)
    paths = [
        path
        for path in benchmark_files(benchmark or list(EVAL_BENCHMARK_NAMES))
        if split_scrubbed_stem(path)[1] in wanted and is_complete(path)
    ]
    stale = paths if force else [path for path in paths if not is_cached(path)]
    typer.echo(f"{len(paths)} complete files, {len(stale)} " + ("forced" if force else "without a current cache"))
    job = partial(evaluate_or_load, cache_dir=BENCHMARK_EVAL_DIR, force=force)
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(stale) or 1))) as pool:
        for path, result in zip(stale, pool.map(job, stale)):
            row = file_frame([result]).iloc[0]
            typer.echo(f"{path}: recall={row['recall']:.3f} precision={row['precision']:.3f}")
    if not skip_null:
        null = calibration.load_null()
        typer.echo(f"calibration null table: {len(null)} rows")


if __name__ == "__main__":
    app()
