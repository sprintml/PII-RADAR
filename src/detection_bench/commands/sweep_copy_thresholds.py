"""Sweep PII-RADAR's copy threshold over every scrubbed file that recorded its gate, benchmarks and stories alike.

    python -m src.detection_bench.commands.sweep_copy_thresholds --scrubber radar_text
    python -m src.detection_bench.commands.sweep_copy_thresholds --scrubber radar_text --family corpus --workers 2

A PII-RADAR run writes the gate's P(copy) per token (`radar_copy_probabilities`); `src/detection_bench/benchmarks/copy_thresholds.py`
re-applies any other `copy_thr` to it on CPU, so the operating points of the gate come out of the files a run
already produced. This is the one entry point for both families: the seven external benchmarks
(`data/detection_bench/scrubbed/<benchmark>/documents.<scrubber>.jsonl`, scored against their gold spans) and the story corpora
(`data/detection_bench/scrubbed/{external,ours,mock}/<split>.<scrubber>.jsonl` -- privasis_english and mockaroo_world among them,
scored against their `user_id` profiles). Files without the column are skipped, and a file whose cache already
carries its current source stamp is a no-op, so the postprocess jobs can run it unconditionally.

Each file is swept on both halves of the held-out split, and the line printed per file is the protocol itself: the
threshold chosen on the calibration tenth, scored on the evaluation nine tenths.
"""

from __future__ import annotations

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.benchmarks import copy_thresholds
from src.detection_bench.common.paths import split_scrubbed_stem

app = typer.Typer(add_completion=False)

FAMILIES = (copy_thresholds.BENCHMARK_FAMILY, copy_thresholds.CORPUS_FAMILY)
ALL_FAMILIES = "all"


@app.command()
def main(
    scrubber: list[str] | None = typer.Option(
        None, "--scrubber", help="Scrubber tags to sweep (repeatable); default every tag that carries the gate."
    ),
    family: str = typer.Option(
        ALL_FAMILIES, "--family", help=f"Which files to sweep: {ALL_FAMILIES}, {', '.join(FAMILIES)}."
    ),
    workers: int = typer.Option(4, help="Worker processes; a file's thresholds are spread over them."),
    force: bool = typer.Option(False, help="Re-score even when a current sweep cache exists."),
) -> None:
    """Sweep and cache the copy-threshold grid for every gated file of the chosen scrubbers."""
    if family != ALL_FAMILIES and family not in FAMILIES:
        raise typer.BadParameter(f"--family must be {ALL_FAMILIES} or one of {FAMILIES}, got {family!r}")
    families = FAMILIES if family == ALL_FAMILIES else (family,)
    wanted = frozenset(scrubber) if scrubber else None
    paths = copy_thresholds.sweepable_files(wanted, families=families)
    stale = [path for path in paths if force or not copy_thresholds.is_cached(path)]
    typer.echo(f"{len(paths)} files carry the gate column, {len(stale)} to sweep")
    if not stale:
        return
    sweeps = copy_thresholds.sweep_or_load_many(stale, workers=workers, force=force)
    for path, results in zip(stale, sweeps):
        frame = copy_thresholds.sweep_frame(results)
        # F1 needs both halves; on the single-person benchmarks precision is not reportable, so rank on recall.
        metric = "f1" if frame.f1.notna().any() else "recall"
        calibrated = copy_thresholds.calibrated_frame(frame, metric=metric)
        name = f"{path.parent.name}/{split_scrubbed_stem(path)[1]}"
        if calibrated.empty:
            typer.echo(f"{name}: swept, no calibrated threshold ({metric} is undefined on the calibration split)")
            continue
        row = calibrated.iloc[0]
        typer.echo(
            f"{name}: calibrated copy_thr={row.calibrated_copy_threshold:g} -> eval {metric}={row[metric]:.3f} "
            f"(recall={row.recall:.3f} precision={row.precision:.3f}); "
            f"at {copy_thresholds.DEFAULT_COPY_THRESHOLD:g}: {row[f'{metric}_at_default']:.3f}, "
            f"oracle {row[f'oracle_{metric}']:.3f} at {row.oracle_copy_threshold:g}"
        )


if __name__ == "__main__":
    app()
