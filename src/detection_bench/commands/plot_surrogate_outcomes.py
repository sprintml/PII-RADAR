"""Grade the rewriters' benchmark replacements of the verifiable kinds and draw them.

    python -m src.detection_bench.commands.plot_surrogate_outcomes
    python -m src.detection_bench.commands.plot_surrogate_outcomes --workers 8 --out-dir outputs/detection_bench/surrogate_outcomes

Reads the replaced-span table of every complete rewriter output under `data/detection_bench/scrubbed/<benchmark>/` whose tag is in
`FANCY_NAMES` (a missing or stale table is built first, so run this through slurm), grades every replaced span of
`structural_checks.VERIFIABLE_KINDS` as Placeholder / Invalid / Valid, adds the benchmarks'
own values as the reference, and writes the long frame, the pooled table, the kind x system valid pivot, the failure
reasons (CSV), the two LaTeX floats and the figures (`_bars`, one `_by_kind_<kind>` per kind and their colour key
`_by_kind_legend`; PDF + PNG) to `--out-dir`. The
categories and their rules live in `src/detection_bench/benchmarks/surrogate_outcomes.py` and `src/detection_bench/benchmarks/structural_checks.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import replaced_spans, surrogate_outcomes
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.benchmarks.structural_checks import VERIFIABLE_KINDS
from src.detection_bench.common.paths import OUTPUTS_DIR, split_scrubbed_stem
from src.detection_bench.common.plot_utils import FANCY_NAMES, setup_matplotlib
from src.detection_bench.common.scrubber_names import is_rewrite_scrubber

DEFAULT_OUT_DIR = OUTPUTS_DIR / "surrogate_outcomes"


def rewriter_paths() -> list[Path]:
    """Every complete scrubbed benchmark file of a rewriter in the `FANCY_NAMES` allowlist."""
    return [
        path
        for path in bench.benchmark_files()
        if is_rewrite_scrubber(split_scrubbed_stem(path)[1])
        and split_scrubbed_stem(path)[1] in FANCY_NAMES
        and bench.is_complete(path)
    ]


def main(
    workers: Annotated[int, typer.Option(help="Processes for the tables that must be (re)built.")] = 4,
    out_dir: Annotated[Path, typer.Option(help="Where the CSVs, the LaTeX floats and the figures go.")] = DEFAULT_OUT_DIR,
) -> None:
    """Build and write the replacement-outcome tables and figures."""
    setup_matplotlib()
    paths = rewriter_paths()
    typer.echo(f"{len(paths)} rewriter outputs; tables to build: {sum(not replaced_spans.is_cached(p) for p in paths)}")
    replaced = replaced_spans.load_many(paths, workers=workers)
    gold = replaced_spans.load_gold(EVAL_BENCHMARK_NAMES)
    order = [tag for tag in FANCY_NAMES if is_rewrite_scrubber(tag)]
    outcomes = surrogate_outcomes.build(
        replaced.spans, gold, kinds=VERIFIABLE_KINDS, order=order, names=FANCY_NAMES
    )
    written = surrogate_outcomes.write(outcomes, out_dir)
    typer.echo(outcomes.pooled.round(3).to_string())
    typer.echo(outcomes.by_kind.round(3).to_string())
    typer.echo("\n".join(str(path) for path in written))


if __name__ == "__main__":
    typer.run(main)
