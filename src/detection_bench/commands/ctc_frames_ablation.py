"""The CTC frames-per-token ablation on its own: 3, 5, 30 and 100 frames per source token against PII-RADAR's 10.

    uv run python -m src.detection_bench.commands.ctc_frames_ablation

Writes to outputs/detection_bench/radar_ablations/ctc_frames/:

- `ctc_frames_summary.csv` / `.tex`: detection (token and span precision, recall, F1 at one copy threshold) and
  replacement quality (valid share, share from the profile, distinct values per span) for 3, 5, 10, 30 and 100
  frames per token, read from the tables the two ablation notebooks already saved. PII-RADAR's checkpoints 7029 and
  8591, one save interval either side of the ablations' step 7810, give the range the recipe moves by itself.
- `ctc_frames_fit.csv` (pooled) and `ctc_frames_fit_by_benchmark.csv`: does each replacement fit into its CTC frames
  (`src/detection_bench/benchmarks/ctc_capacity.py`).
- `ctc_frames_fit.pdf` / `.png`: per frame setting, the share of replacements that fill every frame of their span.

All runs stopped at training step 7810, so they compare with each other, not with the finished PII-RADAR model.
The 3- and 5-frame runs trained on data rebuilt for their frame count; the 30- and 100-frame runs on PII-RADAR's own
data, which fits any larger frame count.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
import typer
from tokenizers import Tokenizer

from src.detection_bench.benchmarks import ctc_capacity
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import OUTPUTS_DIR, SCRUBBED_DIR
from src.detection_bench.common.plot_utils import COLORS_LIST, FIGURE_SIZE_ONECOL_IN, setup_matplotlib

ABLATION_DIR: Final = OUTPUTS_DIR / "radar_ablations"
OUT_DIR: Final = ABLATION_DIR / "ctc_frames"
# The ablations' step, and the checkpoints one save interval either side (the recipe's own drift).
REFERENCE: Final = "radar_ckpts_7810"
NEIGHBOURS: Final = ("radar_ckpts_7029", "radar_ckpts_8591")
# One run per frame setting, in frame order (PII-RADAR's 10 in the middle).
FRAME_SETTINGS: Final = (
    "radar_abl_frames3", "radar_abl_frames5", REFERENCE, "radar_abl_frames30", "radar_abl_frames100"
)
SYSTEMS: Final = (*FRAME_SETTINGS, *NEIGHBOURS)
LABEL_BY_SYSTEM: Final = {
    "radar_abl_frames3": "3 frames per token",
    "radar_abl_frames5": "5 frames per token",
    "radar_abl_frames30": "30 frames per token",
    "radar_abl_frames100": "100 frames per token",
    REFERENCE: "10 frames per token (PII-RADAR, step 7810)",
    "radar_ckpts_7029": "10 frames per token (PII-RADAR, step 7029)",
    "radar_ckpts_8591": "10 frames per token (PII-RADAR, step 8591)",
}
# The copy threshold the ablation notebook reports at (its RADAR_COPY_THRESHOLD).
COPY_THRESHOLD: Final = 0.9
DETECTION_CSV: Final = ABLATION_DIR / f"summary_radar_abl_own_evidence_{COPY_THRESHOLD:g}.csv"
SHAPE_CSV: Final = ABLATION_DIR / "shape_summary_radar_abl.csv"
DETECTION_COLUMNS: Final = tuple(
    (level, metric) for level in ("Token", "Span") for metric in ("Precision", "Recall", "F1")
)
SHAPE_COLUMNS: Final = ("Valid (verifiable kinds)", "From the profile", "Distinct / spans")
SHAPE_VALUE: Final = "Value"
RANGE_LABEL: Final = "10 frames per token, range over steps 7029-8591"

app = typer.Typer(add_completion=False)


def scrubbed_files(system: str, scrubbed_dir: Path) -> dict[str, Path]:
    """The system's scrubbed file on every evaluation benchmark; stops if one is missing."""
    files = {name: scrubbed_dir / name / f"documents.{system}.jsonl" for name in EVAL_BENCHMARK_NAMES}
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{system} is missing scrubbed files: {missing}")
    return files


def read_saved(path: Path, columns: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """The given columns of a saved ablation table (two header rows, scrub tag first), for SYSTEMS only."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the ablation notebooks first")
    table = pd.read_csv(path, header=[0, 1], index_col=0)
    missing = [system for system in SYSTEMS if system not in table.index]
    if missing:
        raise KeyError(f"{path} has no rows for {missing}")
    return table.loc[list(SYSTEMS), list(columns)].astype(float)


def summary_table() -> pd.DataFrame:
    """Detection and replacement quality per frame setting, plus the 10-frame range over neighbouring checkpoints."""
    detection = read_saved(DETECTION_CSV, DETECTION_COLUMNS)
    detection.columns = [f"{level} {metric.lower()}" for level, metric in DETECTION_COLUMNS]
    shape = read_saved(SHAPE_CSV, [(name, SHAPE_VALUE) for name in SHAPE_COLUMNS])
    shape.columns = list(SHAPE_COLUMNS)
    table = detection.join(shape)
    tens = table.loc[[REFERENCE, *NEIGHBOURS]]
    shown = table.loc[list(FRAME_SETTINGS)].rename(index=LABEL_BY_SYSTEM)
    band = pd.DataFrame(
        {column: [f"{tens[column].min():.3f}-{tens[column].max():.3f}"] for column in table.columns},
        index=[RANGE_LABEL],
    )
    return pd.concat([shown.map(lambda value: f"{value:.3f}"), band])


def fit_tables(scrubbed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The pooled and per-benchmark frame-fit tables over SYSTEMS."""
    pooled, by_benchmark = [], []
    for system in SYSTEMS:
        export = ctc_capacity.export_dir(system)
        frames = ctc_capacity.frames_per_token(export)
        tokenizer = Tokenizer.from_file(str(export / ctc_capacity.TOKENIZER_FILE))
        fits = ctc_capacity.system_fits(system, scrubbed_files(system, scrubbed_dir), tokenizer)
        typer.echo(f"{system}: {frames} frames per token, {len(fits)} replaced spans")
        pooled.append(ctc_capacity.fit_row(system, frames, fits))
        for benchmark in EVAL_BENCHMARK_NAMES:
            subset = [fit for fit in fits if fit.benchmark == benchmark]
            by_benchmark.append({"benchmark": benchmark} | ctc_capacity.fit_row(system, frames, subset))
    return ctc_capacity.fit_table(pooled), pd.DataFrame(by_benchmark)


def fit_figure(pooled: pd.DataFrame, path_stem: Path) -> None:
    """Bars: per frame setting, the share of replacements that fill every frame of their span (possibly cut short)."""
    frames = [str(pooled.loc[system, "frames_per_token"]) for system in FRAME_SETTINGS]
    shares = [100 * pooled.loc[system, "share_using_every_frame"] for system in FRAME_SETTINGS]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE_ONECOL_IN)
    bars = axis.bar(frames, shares, color=COLORS_LIST[: len(FRAME_SETTINGS)])
    axis.bar_label(bars, fmt="%.2f%%", padding=2)
    axis.set_xlabel("CTC frames per source token")
    axis.set_ylabel("Replacements that fill\nevery frame (%)")
    axis.set_ylim(0, 1.2 * max(shares))
    figure.tight_layout()
    for suffix in (".pdf", ".png"):
        figure.savefig(path_stem.with_suffix(suffix), dpi=300)
    plt.close(figure)


def write(table: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    """Save one table as CSV and remember its path."""
    table.to_csv(path)
    outputs.append(path)


@app.command()
def main(scrubbed_dir: Path = SCRUBBED_DIR, out_dir: Path = OUT_DIR) -> None:
    """Build the CTC frames-per-token ablation tables and figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_matplotlib()
    outputs: list[Path] = []
    summary = summary_table()
    write(summary, out_dir / "ctc_frames_summary.csv", outputs)
    (out_dir / "ctc_frames_summary.tex").write_text(summary.to_latex())
    outputs.append(out_dir / "ctc_frames_summary.tex")
    pooled, by_benchmark = fit_tables(scrubbed_dir)
    write(pooled, out_dir / "ctc_frames_fit.csv", outputs)
    write(by_benchmark, out_dir / "ctc_frames_fit_by_benchmark.csv", outputs)
    fit_figure(pooled, out_dir / "ctc_frames_fit")
    outputs += [out_dir / "ctc_frames_fit.pdf", out_dir / "ctc_frames_fit.png"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        typer.echo(summary.to_string())
        typer.echo(pooled.round(4).to_string())
    typer.echo("\n".join(str(path.resolve()) for path in outputs))


if __name__ == "__main__":
    app()
