"""How much of each scrubber's cost is the engine: `transformers` versus vLLM, side by side.

    uv run python -m src.detection_bench.commands.cost_engine_comparison
    uv run python -m src.detection_bench.commands.cost_engine_comparison --out-dir outputs/detection_bench/scrub_cost \
        --protocol full

Prints one block per protocol (`full`, `matched`, `sampled` -- see `src.detection_bench.scrub_cost.engines`) and
writes `engine_comparison.csv`, one row per (system, protocol). The measurement lives in
`src.detection_bench.scrub_cost.engines`, so this table and the paper's cost tables cannot quote different numbers for the same run.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Annotated

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.common.paths import OUTPUTS_DIR
from src.detection_bench.scrub_cost.engines import (
    FULL,
    PROTOCOL_FAMILIES,
    ROWS,
    Comparison,
    Rate,
    compare,
    corpus_documents,
    drift,
    rates_for,
)
from src.detection_bench.scrub_cost.pooling import DEFAULT_RUNS, benchmark_characters

app = typer.Typer(add_completion=False)

DEFAULT_OUT_DIR = OUTPUTS_DIR / "scrub_cost"
CSV_NAME = "engine_comparison.csv"
CSV_COLUMNS = (
    "protocol", "system", "tag", "track",
    "transformers_s_per_doc", "vllm_s_per_doc", "speedup",
    "transformers_gpu_h_per_1m", "vllm_gpu_h_per_1m",
    "transformers_documents", "vllm_documents", "borrowed_from", "cross_protocol",
)
MISSING = "---"


def _cell(rate: Rate | None, digits: int = 4) -> str:
    return MISSING if rate is None else f"{rate.seconds_per_document:.{digits}f}"


def _gpu_hours(rate: Rate | None) -> str:
    return MISSING if rate is None else f"{rate.gpu_hours_per_million:.1f}"


CROSS_MARK = "*"


def _speedup(comparison: Comparison) -> str:
    speedup = comparison.speedup
    if speedup is None:
        return MISSING
    return f"{speedup:.1f}x{CROSS_MARK if comparison.cross_protocol else ''}"


def _print_block(protocol: str, comparisons: list[Comparison], documents: int) -> None:
    width = max(len(c.row.label) for c in comparisons)
    covered = {c.transformers.documents for c in comparisons if c.transformers} | {
        c.vllm.documents for c in comparisons if c.vllm
    }
    population = f"{min(covered):,}-{max(covered):,}" if len(covered) > 1 else f"{min(covered):,}"
    typer.echo(f"\n=== {protocol}  (timed on {population} of the {documents:,} documents) ===")
    typer.echo(
        f"{'System':<{width}}  {'tf s/doc':>9}  {'vllm s/doc':>10}  {'speedup':>9}  "
        f"{'tf GPU-h/1M':>11}  {'vllm GPU-h/1M':>13}"
    )
    track = ""
    for c in comparisons:
        if c.row.track != track:
            track = c.row.track
            typer.echo(f"-- {track}")
        notes = []
        if c.vllm is not None and c.vllm.borrowed_from:
            notes.append(f"shares {c.vllm.borrowed_from}")
        if c.cross_protocol:
            measured = " vs ".join(
                f"{name}={rate.protocol}"
                for name, rate in (("tf", c.transformers), ("vllm", c.vllm))
                if rate is not None
            )
            notes.append(measured)
        typer.echo(
            f"{c.row.label:<{width}}  {_cell(c.transformers):>9}  {_cell(c.vllm):>10}  "
            f"{_speedup(c):>9}  {_gpu_hours(c.transformers):>11}  {_gpu_hours(c.vllm):>13}"
            f"{'  (' + '; '.join(notes) + ')' if notes else ''}"
        )
    if any(c.cross_protocol for c in comparisons):
        typer.echo(
            f"{CROSS_MARK} the two engines were measured on different populations; the ratio is an estimate."
        )


def _rows_for_csv(protocol: str, comparisons: list[Comparison]) -> list[dict[str, object]]:
    return [
        {
            "protocol": protocol,
            "system": c.row.label,
            "tag": c.row.tag,
            "track": c.row.track,
            "transformers_s_per_doc": _cell(c.transformers, 6),
            "vllm_s_per_doc": _cell(c.vllm, 6),
            "speedup": MISSING if c.speedup is None else f"{c.speedup:.2f}",
            "transformers_gpu_h_per_1m": _gpu_hours(c.transformers),
            "vllm_gpu_h_per_1m": _gpu_hours(c.vllm),
            "transformers_documents": c.transformers.documents if c.transformers else MISSING,
            "vllm_documents": c.vllm.documents if c.vllm else MISSING,
            "borrowed_from": (c.vllm.borrowed_from if c.vllm else "") or "",
            "cross_protocol": c.cross_protocol,
        }
        for c in comparisons
    ]


@app.command()
def main(
    runs: Annotated[Path, typer.Option(help="runs.csv from src.detection_bench.commands.scrub_cost_report.")] = DEFAULT_RUNS,
    out_dir: Annotated[Path, typer.Option(help="Where engine_comparison.csv goes.")] = DEFAULT_OUT_DIR,
    protocol: Annotated[
        str, typer.Option(help="Restrict to one protocol; by default every protocol with measurements.")
    ] = "",
) -> None:
    """Pair each system's two engines and print what the engine alone is worth."""
    wanted = [protocol] if protocol else list(PROTOCOL_FAMILIES)
    unknown = sorted(set(wanted) - set(PROTOCOL_FAMILIES))
    if unknown:
        raise typer.BadParameter(f"unknown protocol(s) {unknown}; expected one of {sorted(PROTOCOL_FAMILIES)}")

    chars_by_benchmark, documents, _characters = benchmark_characters()
    documents_by_benchmark = corpus_documents()

    rates_by_protocol = {
        name: rates_for(runs, chars_by_benchmark, documents_by_benchmark, protocol=name) for name in wanted
    }
    csv_rows: list[dict[str, object]] = []
    for name, rates in rates_by_protocol.items():
        # A protocol that never measured one engine borrows it from the full-population rates, so the
        # Anonymizers -- sampled on transformers, full on vLLM -- still report the ratio they exist for.
        comparisons = compare(
            rates, protocol=name, rows=ROWS, fallback=None if name == FULL else rates_by_protocol.get(FULL)
        )
        if not comparisons:
            typer.echo(f"\n=== {name} === no measurement covers all seven benchmarks yet")
            continue
        _print_block(name, comparisons, documents)
        csv_rows.extend(_rows_for_csv(name, comparisons))

    # The control: the systems measured BOTH ways say how far a sampled rate sits from the corpus rate it
    # stands in for, which is the correction every sample-only row silently carries.
    full = rates_by_protocol.get(FULL, {})
    for name in wanted:
        if name == FULL:
            continue
        ratios = drift(full, rates_by_protocol.get(name, {}))
        if not ratios:
            continue
        typer.echo(f"\n{name} vs full-population, where both exist (sampled s/doc / full s/doc):")
        for (tag, engine), ratio in sorted(ratios.items()):
            typer.echo(f"  {tag:30s} {engine:12s} {ratio:5.2f}x")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CSV_NAME
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)
    typer.echo(f"\n-> {path}")


if __name__ == "__main__":
    app()
