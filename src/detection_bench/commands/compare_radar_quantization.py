"""Strict span / token F1 of the 4B PII-RADAR export in bf16 against its int8 and nf4 runs, per benchmark.

Reads `outputs/detection_bench/strict_eval/strict_by_file.csv` as `src.detection_bench.commands.strict_eval_table`
writes it (run that first, after `src.detection_bench.commands.warm_benchmark_eval --scrubber <tag>` has scored the
new outputs), and prints one table per metric with
the quantized columns as deltas from bf16, plus the micro average over every benchmark's gold spans.

    uv run python -m src.detection_bench.commands.compare_radar_quantization
    uv run python -m src.detection_bench.commands.compare_radar_quantization --tag radar_qwen3_4b_full --tag radar_qwen3_4b_full_int8
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from src.detection_bench.common.paths import OUTPUTS_DIR

STRICT_BY_FILE = OUTPUTS_DIR / "strict_eval" / "strict_by_file.csv"
BF16_TAG = "radar_qwen3_4b_full"
DEFAULT_TAGS: tuple[str, ...] = (BF16_TAG, f"{BF16_TAG}_int8", f"{BF16_TAG}_nf4")
METRICS: tuple[tuple[str, str, str, str], ...] = (
    # metric column, hit count, denominator, label
    ("f1_strict", "tp", "gold_spans", "strict span F1"),
    ("recall_strict", "tp", "gold_spans", "strict span recall"),
    ("token_f1", "token_tp", "pii_tokens", "token F1"),
)
MICRO = "micro (all benchmarks)"


def _micro(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Pool each tag's benchmarks: for recall, hits over gold; for an F1, 2tp / (2tp + fp + fn) from the row counts."""
    rows = []
    for tag, group in frame.groupby("scrubber"):
        if metric == "recall_strict":
            value = group["tp"].sum() / group["gold_spans"].sum()
        elif metric == "f1_strict":
            tp, fp = group["tp"].sum(), group["fp"].sum()
            fn = group["gold_spans"].sum() - tp
            value = 2 * tp / (2 * tp + fp + fn)
        else:
            tp, fp, fn = group["token_tp"].sum(), group["token_fp"].sum(), group["token_fn"].sum()
            value = 2 * tp / (2 * tp + fp + fn)
        rows.append((tag, value))
    return pd.Series(dict(rows), name=MICRO)


def main(
    tag: list[str] = typer.Option(list(DEFAULT_TAGS), "--tag", help="Scrubber tags, the first one the reference."),
    table: Path = typer.Option(STRICT_BY_FILE, "--table", help="strict_eval_table's per-file CSV."),
) -> None:
    frame = pd.read_csv(table)
    frame = frame[frame["scrubber"].isin(tag)]
    missing = sorted(set(tag) - set(frame["scrubber"]))
    if missing:
        typer.echo(f"no scored rows for {missing}; score them with src.detection_bench.commands.warm_benchmark_eval and src.detection_bench.commands.strict_eval_table")
    reference = tag[0]
    pd.set_option("display.width", 200)
    for metric, _hits, _denominator, label in METRICS:
        pivot = frame.pivot(index="benchmark", columns="scrubber", values=metric)
        pivot.loc[MICRO] = _micro(frame, metric)
        pivot = pivot.reindex(columns=[name for name in tag if name in pivot.columns])
        out = pivot.copy()
        formatters = {name: "{:.4f}".format for name in pivot.columns}
        for name in pivot.columns:
            if name != reference and reference in pivot.columns:
                out[f"{name} Δ"] = pivot[name] - pivot[reference]
                formatters[f"{name} Δ"] = "{:+.4f}".format
        typer.echo(f"\n{label}")
        typer.echo(out.to_string(formatters=formatters))


if __name__ == "__main__":
    typer.run(main)
