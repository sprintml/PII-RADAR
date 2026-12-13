"""Strict benchmark metrics of every `radar_ckpts` checkpoint: PII-RADAR's training curve on the seven benchmarks.

    uv run python -m src.detection_bench.commands.radar_checkpoint_curve
    uv run python -m src.detection_bench.commands.radar_checkpoint_curve --reference pii_radar --workers 8

Read-only over the warm eval caches (`bash_scripts/detection_bench/run_radar_checkpoints.sbatch` writes the
`radar_ckpts_<step>` files, `bash_scripts/detection_bench/warm_benchmark_eval.sbatch` scores them): a (tag, benchmark)
pair without a file or a current cache is
listed and skipped, never scored here. Every result is narrowed to the kinds PII-RADAR claims inside `PII_KINDS`, as in
`src/detection_bench/commands/strict_eval_table.py`, and read strictly. The complete-gold row pools the hit counts of the benchmarks whose
gold marks every person (Nemotron, pii-masking-300k, REDACT) into one micro average; precision is only read there,
since single-person gold makes every other person's PII a false positive.

Writes `curve_by_benchmark.csv`, `curve_complete_gold.csv` and `curve.png` under
`outputs/detection_bench/radar_checkpoints/`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.detection_bench.common.env import load_project_env

load_project_env()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import typer

from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import kind_scope
from src.detection_bench.benchmarks.labels import PII_KINDS
from src.detection_bench.benchmarks.persons import COMPLETE_GOLD_BENCHMARKS
from src.detection_bench.benchmarks.radar_checkpoints import checkpoint_step
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import BENCHMARK_EVAL_DIR, OUTPUTS_DIR, split_scrubbed_stem
from src.detection_bench.common.scrubber_names import RADAR_CHECKPOINT_TAGS

OUT_DIR = OUTPUTS_DIR / "radar_checkpoints"
POOLED_BENCHMARK = "complete_gold"
# Hit counts and their denominators: strict recall times its denominator is exactly the hit count, so rows pool.
COUNT_COLUMNS = ("gold_spans", "span_hits", "tp", "fp", "pii_tokens", "token_hits", "token_tp", "token_fp")
RATE_COLUMNS = (
    "span_recall", "span_fnr", "span_precision", "span_f1",
    "token_recall", "token_fnr", "token_precision", "token_f1",
)

app = typer.Typer(add_completion=False)


def file_counts(path: Path) -> dict[str, object]:
    """One cached file's strict counts within PII-RADAR's claimed kinds; loads one result at a time to bound memory."""
    result = bench.load_cached(path, cache_dir=BENCHMARK_EVAL_DIR)
    if result is None:
        raise RuntimeError(f"{path} lost its cache between the listing and the read")
    scrubber = str(result["scrubber"])
    restricted = kind_scope.restrict_result(result, kind_scope.claimed_scope(scrubber, PII_KINDS))
    row = bench.file_frame([restricted], mode=bench.STRICT).iloc[0]
    return {
        "benchmark": row["benchmark"],
        "scrubber": scrubber,
        "step": checkpoint_step(scrubber),
        "gold_spans": row["gold_spans"],
        "span_hits": row["recall_strict"] * row["gold_spans"],
        "tp": row["tp"],
        "fp": row["fp"],
        "pii_tokens": row["pii_tokens"],
        "token_hits": row["token_recall"] * row["pii_tokens"],
        "token_tp": row["token_tp"],
        "token_fp": row["token_fp"],
    }


def with_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """Recall, FNR, precision and F1 on both levels, from (pooled) hit counts."""
    span_recall = counts["span_hits"] / counts["gold_spans"]
    span_precision = counts["tp"] / (counts["tp"] + counts["fp"])
    token_recall = counts["token_hits"] / counts["pii_tokens"]
    token_precision = counts["token_tp"] / (counts["token_tp"] + counts["token_fp"])
    return counts.assign(
        span_recall=span_recall,
        span_fnr=1 - span_recall,
        span_precision=span_precision,
        span_f1=2 * span_precision * span_recall / (span_precision + span_recall),
        token_recall=token_recall,
        token_fnr=1 - token_recall,
        token_precision=token_precision,
        token_f1=2 * token_precision * token_recall / (token_precision + token_recall),
    )


def pooled_complete_gold(by_file: pd.DataFrame) -> pd.DataFrame:
    """The micro average over the complete-gold benchmarks, for tags that have all of them."""
    complete = by_file[by_file["benchmark"].isin(COMPLETE_GOLD_BENCHMARKS)]
    covered = complete.groupby("scrubber")["benchmark"].nunique()
    whole = covered[covered == len(COMPLETE_GOLD_BENCHMARKS)].index
    sums = complete[complete["scrubber"].isin(whole)].groupby("scrubber")[list(COUNT_COLUMNS)].sum().reset_index()
    sums.insert(0, "benchmark", POOLED_BENCHMARK)
    sums.insert(2, "step", sums["scrubber"].map(checkpoint_step))
    return with_rates(sums)


def plot_curve(by_file: pd.DataFrame, pooled: pd.DataFrame, references: Mapping[str, pd.DataFrame], path: Path) -> None:
    """Span / token FNR per benchmark and the complete-gold micro FNR and precision against the training step."""
    curve = pd.concat([by_file, pooled]).dropna(subset=["step"])
    long = curve.melt(
        id_vars=["benchmark", "step"], value_vars=["span_fnr", "token_fnr"], var_name="metric", value_name="value"
    )
    sns.set_theme(style="whitegrid", context="paper")
    grid = sns.relplot(
        data=long, x="step", y="value", hue="benchmark", col="metric", kind="line", marker="o",
        facet_kws={"sharey": False}, height=3.4, aspect=1.3,
    )
    for metric, ax in grid.axes_dict.items():
        for tag, frame in references.items():
            for value in frame.loc[frame["benchmark"] == POOLED_BENCHMARK, metric]:
                ax.axhline(value, color="black", linestyle="--", linewidth=0.8, label=f"{tag} ({POOLED_BENCHMARK})")
        ax.set_xlabel("training step")
        ax.set_ylabel(metric.replace("_", " "))
    dashed = f"; dashed: {', '.join(references)} ({POOLED_BENCHMARK})" if references else ""
    grid.figure.suptitle(f"radar_ckpts: strict FNR within PII-RADAR's claimed kinds{dashed}", y=1.02)
    grid.figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(grid.figure)


@app.command()
def main(
    reference: list[str] = typer.Option(
        ["pii_radar"], "--reference", help="Other tags scored beside the curve (repeatable)."
    ),
    workers: int = typer.Option(8, help="Processes reading caches in parallel."),
    out_dir: Path = typer.Option(OUT_DIR, help="Where the CSVs and the figure go."),
) -> None:
    """Tabulate and plot the strict metrics of every cached `radar_ckpts_<step>` file."""
    tags: Sequence[str] = (*RADAR_CHECKPOINT_TAGS, *reference)
    on_disk = {
        (split_scrubbed_stem(path)[1], path.parent.name): path
        for path in bench.benchmark_files(EVAL_BENCHMARK_NAMES)
        if split_scrubbed_stem(path)[1] in tags
    }
    ready = [path for path in on_disk.values() if bench.is_complete(path) and bench.is_cached(path)]
    absent = [(tag, name) for tag in tags for name in EVAL_BENCHMARK_NAMES if (tag, name) not in on_disk]
    unscored = sorted(key for key, path in on_disk.items() if path not in ready)
    typer.echo(f"{len(ready)} cached files; {len(absent)} (tag, benchmark) pairs without a file, {len(unscored)} unscored")
    if unscored:
        typer.echo(f"unscored: {unscored}")
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(file_counts, ready))
    if not rows:
        raise typer.Exit(code=1)
    by_file = with_rates(pd.DataFrame(rows)).sort_values(["scrubber", "benchmark"]).reset_index(drop=True)
    pooled = pooled_complete_gold(by_file)

    out_dir.mkdir(parents=True, exist_ok=True)
    by_file.to_csv(out_dir / "curve_by_benchmark.csv", index=False)
    pooled.to_csv(out_dir / "curve_complete_gold.csv", index=False)
    curve_files = by_file[by_file["step"].notna()]
    curve_pooled = pooled[pooled["step"].notna()]
    references = {tag: pooled[pooled["scrubber"] == tag] for tag in reference}
    if curve_files.empty:
        typer.echo("no checkpoint is cached yet; skipping the figure")
    else:
        plot_curve(curve_files, curve_pooled, references, out_dir / "curve.png")

    pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
    shown = ["scrubber", "step", "span_fnr", "token_fnr", "span_precision", "token_precision", "span_f1"]
    typer.echo(f"\n=== {POOLED_BENCHMARK} micro ({', '.join(COMPLETE_GOLD_BENCHMARKS)}), strict, claimed kinds ===")
    typer.echo(pooled.sort_values("step", na_position="last")[shown].set_index("scrubber").round(4).to_string())
    fnr = by_file.pivot_table(index="scrubber", columns="benchmark", values="span_fnr")
    fnr = fnr.loc[sorted(fnr.index, key=lambda tag: (checkpoint_step(tag) is None, checkpoint_step(tag) or 0))]
    typer.echo("\n=== span FNR per benchmark (strict, claimed kinds) ===")
    typer.echo(fnr.round(4).to_string())
    written = "curve_by_benchmark.csv, curve_complete_gold.csv" + ("" if curve_files.empty else ", curve.png")
    typer.echo(f"\nwrote {written} under {out_dir}")


if __name__ == "__main__":
    app()
