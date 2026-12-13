"""Rank-frequency curves of the surrogate values each rewriter puts in every PII kind, pooled over the benchmarks.

    python -m src.detection_bench.commands.plot_value_ranks
    python -m src.detection_bench.commands.plot_value_ranks --workers 8 --top 100 --out-dir outputs/detection_bench/value_ranks

Reads the span-eval cache of every complete output under `data/detection_bench/scrubbed/<benchmark>/` whose tag is in `SYSTEMS`
(a missing or stale cache is computed first, so run this through slurm), ranks the values of every
(scrubber, kind) cell by the replaced spans they stand in, and writes the long frame (one row per rank up to
`--top`), the per-cell summary and four log-log figures -- the per-kind grid of each rank's lift over an even pool
(`_lift`) and of its cumulative share (`_cumulative`), and the same two over every kind's values pooled into one
panel (`_all_lift`, `_all_cumulative`) -- with the benchmarks' own values as the reference curve. Rules in
`src/detection_bench/benchmarks/value_ranks.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import kind_scope, value_ranks, variety
from src.detection_bench.benchmarks.labels import COMMON_KINDS
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import OUTPUTS_DIR, split_scrubbed_stem
from src.detection_bench.common.plot_utils import FANCY_NAMES, setup_matplotlib

DEFAULT_OUT_DIR = OUTPUTS_DIR / "value_ranks"
# The rewriters whose replacements are ranked, in the order they are drawn. Only `--mode replace` runs produce a pool
# of surrogate values, so the Privasis pair is the replace-mode 0.6B and 4B rather than the deletion-mode cleaner.
SYSTEMS: tuple[str, ...] = (
    "openpipe_radar",
    "privasis_cleaner_replace",
    "privasis_cleaner_4b_replace",
    "anonymizer_0_6b",
    "anonymizer_1_7b",
    "anonymizer_4b",
    "radar_lora_2x",
)
# `privasis_cleaner_replace` is not in the `FANCY_NAMES` allowlist (which also selects the systems of the masking
# tables), so its display name lives here.
NAMES = {**FANCY_NAMES, "privasis_cleaner_replace": "Privasis Cleaner 0.6B"}


def rewriter_paths() -> list[Path]:
    """Every complete scrubbed benchmark file of a system in `SYSTEMS`."""
    return [
        path
        for path in bench.benchmark_files()
        if split_scrubbed_stem(path)[1] in SYSTEMS and bench.is_complete(path)
    ]


def main(
    workers: Annotated[int, typer.Option(help="Processes for the caches that must be (re)computed.")] = 4,
    top: Annotated[int, typer.Option(help="Ranks kept per cell and drawn on the x axis.")] = value_ranks.TOP_RANKS,
    min_cell_spans: Annotated[int, typer.Option(help="Replaced spans a cell needs before its curve is drawn.")] = (
        value_ranks.MIN_CELL_SPANS
    ),
    out_dir: Annotated[Path, typer.Option(help="Where the CSVs and the figures go.")] = DEFAULT_OUT_DIR,
) -> None:
    """Build and write the rank-frequency frames and figures."""
    setup_matplotlib()
    paths = rewriter_paths()
    typer.echo(f"{len(paths)} rewriter outputs; caches to compute: {sum(not bench.is_cached(p) for p in paths)}")
    results = bench.evaluate_or_load_many(paths, workers=workers)
    gold_by_benchmark = {
        benchmark: kind_scope.restrict_gold_counters(variety.gold_counters_or_load(benchmark), COMMON_KINDS).values
        for benchmark in EVAL_BENCHMARK_NAMES
    }
    ranks = value_ranks.build(
        results,
        gold_by_benchmark,
        kinds=COMMON_KINDS,
        order=SYSTEMS,
        names=NAMES,
        top=top,
        min_cell_spans=min_cell_spans,
    )
    written = value_ranks.write(ranks, out_dir)
    typer.echo(ranks.cells.round(4).to_string(index=False))
    typer.echo("\n".join(str(path) for path in written))


if __name__ == "__main__":
    typer.run(main)
