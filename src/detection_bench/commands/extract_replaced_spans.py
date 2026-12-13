"""Build the replaced-span tables of the rewriters' benchmark outputs and the benchmarks' gold tables.

    python -m src.detection_bench.commands.extract_replaced_spans --workers 16
    python -m src.detection_bench.commands.extract_replaced_spans --scrubber radar_lora_2x --benchmark spy_legal --force

One eval-identical pass per complete scrubbed file of a rewriter in `FANCY_NAMES` (or `--scrubber`): every replaced
gold span with its document context and, for PII-RADAR, the profile of every document (`src/detection_bench/benchmarks/replaced_spans.py`),
cached as parquet under `data/detection_bench/eval/benchmarks/replaced_spans/`; up-to-date tables are skipped unless `--force`. The
gold tables of every benchmark are built too. Prints the span and profile counts per file. Heavy on Nemotron: run it
through slurm (`bash_scripts/detection_bench/extract_replaced_spans.sbatch`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import replaced_spans
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import split_scrubbed_stem
from src.detection_bench.common.plot_utils import FANCY_NAMES
from src.detection_bench.common.scrubber_names import is_rewrite_scrubber


def rewriter_paths(scrubbers: list[str], benchmarks: list[str]) -> list[Path]:
    """Every complete scrubbed benchmark file of the given rewriters and benchmarks."""
    return [
        path
        for path in bench.benchmark_files()
        if split_scrubbed_stem(path)[1] in scrubbers and path.parent.name in benchmarks and bench.is_complete(path)
    ]


def main(
    workers: Annotated[int, typer.Option(help="Processes for the tables that must be (re)built.")] = 4,
    scrubber: Annotated[
        list[str] | None, typer.Option(help="Rewriter tags (repeatable); default: the rewriters of FANCY_NAMES.")
    ] = None,
    benchmark: Annotated[list[str] | None, typer.Option(help="Benchmarks (repeatable); default: all seven.")] = None,
    force: Annotated[bool, typer.Option(help="Rebuild tables that are up to date.")] = False,
) -> None:
    """Build (or refresh) the replaced-span and gold tables."""
    scrubbers = scrubber or [tag for tag in FANCY_NAMES if is_rewrite_scrubber(tag)]
    benchmarks = benchmark or list(EVAL_BENCHMARK_NAMES)
    paths = rewriter_paths(scrubbers, benchmarks)
    stale = [path for path in paths if force or not replaced_spans.is_cached(path)]
    typer.echo(f"{len(paths)} rewriter outputs of {', '.join(scrubbers)}; tables to build: {len(stale)}")
    replaced = replaced_spans.load_many(paths, workers=workers, force=force)
    gold = replaced_spans.load_gold(benchmarks, force=force)
    spans = replaced.spans.groupby([replaced_spans.BENCHMARK, replaced_spans.SCRUBBER]).size().rename("spans")
    profiles = replaced.profiles.groupby([replaced_spans.BENCHMARK, replaced_spans.SCRUBBER]).size().rename("profiles")
    typer.echo(spans.to_frame().join(profiles, how="left").fillna(0).astype(int).to_string())
    typer.echo(f"gold spans: {len(gold)} over {gold[replaced_spans.BENCHMARK].nunique()} benchmarks")


if __name__ == "__main__":
    typer.run(main)
