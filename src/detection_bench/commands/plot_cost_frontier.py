"""The cost-quality frontier figure: throughput against strict recall, and PII-RADAR's copy-threshold curve.

    python -m src.detection_bench.commands.plot_cost_frontier
    python -m src.detection_bench.commands.plot_cost_frontier --out-dir outputs/detection_bench/cost_frontier --no-strict

Read-only over `outputs/detection_bench/scrub_cost/runs.csv`, `outputs/detection_bench/strict_eval/strict_by_scrubber.csv` and the cached copy-threshold
sweeps, so it runs on the login node; a stale sweep is reported rather than recomputed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.benchmarks import cost_frontier
from src.detection_bench.common.paths import OUTPUTS_DIR
from src.detection_bench.common.plot_utils import setup_matplotlib
from src.detection_bench.scrub_cost.pooling import DEFAULT_RUNS, REFERENCE_TAG

app = typer.Typer(add_completion=False)

DEFAULT_OUT_DIR = OUTPUTS_DIR / "cost_frontier"


@app.command()
def main(
    runs: Annotated[Path, typer.Option(help="runs.csv from src.detection_bench.commands.scrub_cost_report.")] = DEFAULT_RUNS,
    out_dir: Annotated[Path, typer.Option(help="Where the figure and its tables go.")] = DEFAULT_OUT_DIR,
    reference: Annotated[str, typer.Option(help="The highlighted tag, left out of the prior-work frontier.")] = REFERENCE_TAG,
    strict: Annotated[
        bool, typer.Option("--strict/--no-strict", help="Drop rows measured on a shared card or on fewer than seven benchmarks.")
    ] = True,
) -> None:
    """Join the pooled throughput to the strict eval, draw one figure per metric and write them."""
    setup_matplotlib()
    frontier = cost_frontier.build(runs=runs, reference=reference, strict=strict)
    for complaint in frontier.dropped:
        typer.echo(f"drop {complaint}")

    for metric in cost_frontier.METRICS:
        marked = frontier.marked[metric.key]
        typer.echo(f"\n=== {metric.label} ===")
        typer.echo(
            marked[
                [cost_frontier.NAME, cost_frontier.SPEED, metric.score, metric.precision,
                 cost_frontier.DOMINATED_BY, cost_frontier.FRONTIER]
            ].round(3).to_string(index=False)
        )
        on_front = list(marked.loc[marked[cost_frontier.FRONTIER], cost_frontier.NAME])
        prior_front = list(marked.loc[marked[cost_frontier.PRIOR_FRONTIER], cost_frontier.NAME])
        typer.echo(f"prior-work frontier: {', '.join(prior_front)}")
        beaten = cost_frontier.dominated_by_tag(marked, reference, metric)
        typer.echo(f"frontier: {', '.join(on_front)}")
        typer.echo(f"{reference} beats on both axes: {', '.join(beaten[cost_frontier.NAME]) or 'nothing'}")

    paths = cost_frontier.write(frontier, out_dir)
    typer.echo("\n" + "\n".join(f"-> {path}" for path in paths))


if __name__ == "__main__":
    app()
