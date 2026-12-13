"""Extract the false-negative / true-positive gold values of every scrubbed benchmark file.

    python -m src.detection_bench.commands.extract_benchmark_populations
    python -m src.detection_bench.commands.extract_benchmark_populations --benchmark spy_medical --force

One parquet per (benchmark, scrubber) lands in `data/detection_bench/eval/benchmark_populations/`; the blind-MIA
notebook `notebooks/blind_mia_benchmarks.ipynb` reads them. Files still being written by a scrub job
(row count below the registry's expectation) are skipped, existing outputs are reused unless `--force`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.benchmarks.eval import benchmark_files, is_complete
from src.detection_bench.benchmarks.populations import extract_populations
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import BENCHMARK_POPULATIONS_DIR, split_scrubbed_stem
from src.detection_bench.common.plot_utils import FANCY_NAMES

app = typer.Typer(add_completion=False)


@app.command()
def main(
    benchmark: list[str] | None = typer.Option(None, "--benchmark", help="Benchmarks to extract; default all."),
    out_dir: Path | None = typer.Option(None, help="Directory for the parquet files; default data/detection_bench/eval/benchmark_populations."),
    workers: int = typer.Option(6, help="Parallel files."),
    force: bool = typer.Option(False, help="Re-extract files that already have an output."),
) -> None:
    """Scan every complete scrubbed file of the given benchmarks and write its span populations."""
    benchmarks = benchmark or list(EVAL_BENCHMARK_NAMES)
    out_dir = out_dir or BENCHMARK_POPULATIONS_DIR
    paths = [
        path
        for path in benchmark_files(benchmarks)
        if split_scrubbed_stem(path)[1] in FANCY_NAMES and is_complete(path)
    ]
    typer.echo(f"{len(paths)} complete files")
    job = partial(extract_populations, out_dir=out_dir, force=force)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path, target in zip(paths, pool.map(job, paths)):
            typer.echo(f"{path} -> {target}")


if __name__ == "__main__":
    app()
