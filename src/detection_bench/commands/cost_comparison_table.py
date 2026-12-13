"""The cost-comparison LaTeX table, pooled over the seven external benchmarks.

    uv run python -m src.detection_bench.commands.cost_comparison_table
    uv run python -m src.detection_bench.commands.cost_comparison_table \
        --runs outputs/detection_bench/scrub_cost/runs.csv --out outputs/detection_bench/cost_comparison.tex

The measurement -- which runs pool together, how a card shared by concurrent processes is counted, which rows
report another row's generation -- lives in `src.detection_bench.scrub_cost.pooling`, so that this table and the
`benchmarks.cost_frontier` figure can never quote different numbers for the same system. What is left here is
the rendering.
"""

from __future__ import annotations

from pathlib import Path

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.common.paths import OUTPUTS_DIR
from src.detection_bench.scrub_cost.pooling import (
    CPU_DEVICE,
    DEFAULT_RUNS,
    OURS,
    REFERENCE_TAG,
    ROW_BY_TAG,
    ROWS,
    Pooled,
    Row,
    benchmark_characters,
    complaints_for,
    pool_runs,
    timing_for,
)

app = typer.Typer(add_completion=False)

DEFAULT_OUT = OUTPUTS_DIR / "cost_comparison.tex"


def _format(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def _backend_note(rows: list[tuple[Row, Pooled]]) -> str:
    """Which rows ran on vLLM: the OpenPipe rows only once they were re-timed there."""
    pooled_by_tag = {row.tag: pooled for row, pooled in rows}
    openpipe = pooled_by_tag.get("openpipe")
    if openpipe is not None and openpipe.retimed:
        return (
            "The Privasis Cleaner, Anonymizer and OpenPipe rows run on vLLM; the two OpenPipe rows share one "
            "measurement, as detection and replacement are the same two generations rendered differently."
        )
    return "Both Privasis Cleaner rows and both Anonymizer rows run on vLLM."


def _latex(rows: list[tuple[Row, Pooled]], reference: Pooled, documents: int, characters: int) -> str:
    """The table body, with the two tracks as spanning subheadings and `\\ours` on its own last block."""
    width = max(len(row.label) for row, _pooled in rows)
    lines: list[str] = []
    track = ""
    for row, pooled in rows:
        if row.track and row.track != track:
            track = row.track
            if lines:
                lines.append(r"\addlinespace")
            lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textbf{{\textit{{{track}}}}}}} \\")
        # One rule above the untracked block (our rows), not one per row.
        if not row.track and track:
            track = ""
            lines.append(r"\midrule")
        gpu_hours = "---" if row.device == CPU_DEVICE else _format(pooled.gpu_seconds / pooled.documents * 1e6 / 3600.0, 1)
        lines.append(
            f"{row.label:<{width}} & {row.device:<13} & {_format(pooled.seconds_per_document, 4):>6} & "
            f"{_format(pooled.kchars_per_second, 2):>6} & {gpu_hours:>5} & "
            f"{_format(pooled.seconds_per_document / reference.seconds_per_document, 3)} \\\\"
        )
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{\textbf{Cost comparison.} Kchars/s refers to thousands of input characters processed",
            r"per second. Every system is timed one process per card on the same seven external benchmarks",
            f"({documents:,} documents, {characters / documents:.0f} characters on average) and the rate is",
            f"pooled over them. {_backend_note(rows)}",
            r"}",
            r"\label{tab:cost-comparison}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{2pt}",
            r"\resizebox{.49\textwidth}{!}{%",
            r"\begin{tabular}{@{} l c r r r r @{}}",
            r"\toprule",
            r"\textbf{System} & \textbf{Device} & \textbf{s / doc} & \textbf{kchars / s} & "
            rf"\textbf{{GPU-h / 1M docs}} & \textbf{{$\times$ {OURS}}} \\",
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table}",
        ]
    )


@app.command()
def main(
    runs: Path = typer.Option(DEFAULT_RUNS, "--runs", help="runs.csv from src.detection_bench.commands.scrub_cost_report."),
    out: Path = typer.Option(DEFAULT_OUT, "--out", help="Where the LaTeX table goes."),
    strict: bool = typer.Option(
        True, "--strict/--no-strict", help="Drop rows measured on a shared card or on fewer than seven benchmarks."
    ),
) -> None:
    """Pool the benchmark runs per scrubber and print/write the cost-comparison table."""
    chars_by_benchmark, documents, characters = benchmark_characters()
    pooled_by_tag = pool_runs(runs, chars_by_benchmark)

    reported: list[tuple[Row, Pooled]] = []
    for row in ROWS:
        pooled = timing_for(row, pooled_by_tag)
        if pooled is None:
            typer.echo(f"no benchmark runs for {row.tag}")
            continue
        complaints = complaints_for(pooled)
        if complaints:
            typer.echo(f"{'drop' if strict else 'keep'} {row.tag}: {'; '.join(complaints)}")
            if strict:
                continue
        reported.append((row, pooled))

    reference = dict(reported).get(ROW_BY_TAG[REFERENCE_TAG])
    if reference is None:
        raise typer.BadParameter(f"no usable runs for the reference {REFERENCE_TAG!r}; rerun bash_scripts/detection_bench/time_cost_comparison.sbatch")

    table = _latex(reported, reference, documents, characters)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table + "\n", encoding="utf-8")
    typer.echo(table)
    typer.echo(f"\n-> {out}")


if __name__ == "__main__":
    app()
