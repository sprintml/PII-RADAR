"""Redraw one PII-RADAR ablation's precision-recall figure with no figure title and no ringed threshold, by default with
larger text.

    uv run python -m src.detection_bench.commands.plot_ablation_tradeoff
    uv run python -m src.detection_bench.commands.plot_ablation_tradeoff --parameter "Frames per token" --font-scale 1.5
    uv run python -m src.detection_bench.commands.plot_ablation_tradeoff --only-same-step   # only PII-RADAR at step 7810 beside it
    uv run python -m src.detection_bench.commands.plot_ablation_tradeoff --parameter "Frames per token" --only-same-step \
        --setting-suffix "×" --leave-out 5   # legend "Frames per token: 3×, 10×, 30×, 100×", no 5-frame line

Reads the copy-threshold sweep that `notebooks/benchmark_eval_ablations.ipynb` saved (precision and recall of every
system at every copy threshold), so nothing is scored again. Draws it with `radar_ablations.tradeoff_figure` and
writes `<parameter slug>_tradeoff.{pdf,png}` to `--out-dir`, with `_large_text` in the name when the text is scaled up
and `_same_step` under `--only-same-step`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Final

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import typer

from src.detection_bench.benchmarks import radar_ablations
from src.detection_bench.benchmarks.mask_coverage_sweep import write_figures
from src.detection_bench.common.paths import OUTPUTS_DIR
from src.detection_bench.common.plot_utils import setup_matplotlib

DEFAULT_SWEEP: Final = OUTPUTS_DIR / "benchmark_masking_copy_threshold_radar_abl_own_evidence_0.9.csv"
DEFAULT_OUT_DIR: Final = OUTPUTS_DIR / "radar_ablations" / "by_parameter"
# The text sizes of `setup_matplotlib` that `--font-scale` multiplies.
FONT_KEYS: Final = (
    "font.size",
    "axes.titlesize",
    "axes.labelsize",
    "legend.fontsize",
    "xtick.labelsize",
    "ytick.labelsize",
)
FILE_SUFFIX: Final = "_tradeoff"
LARGE_TEXT_SUFFIX: Final = "_large_text"
SAME_STEP_SUFFIX: Final = "_same_step"
# The saved figure is cropped to its content. Without this margin the panel titles lose their top pixels.
SAVE_PAD_IN: Final = 0.05

app = typer.Typer(add_completion=False)


@app.command()
def main(
    parameter: Annotated[str, typer.Option(help="The ablated parameter, as in radar_ablations.PARAMETERS.")] = (
        radar_ablations.PROFILE
    ),
    font_scale: Annotated[float, typer.Option(help="How many times larger than the paper text sizes.")] = 1.4,
    sweep_path: Annotated[Path, typer.Option(help="The sweep CSV the ablation notebook wrote.")] = DEFAULT_SWEEP,
    out_dir: Annotated[Path, typer.Option(help="Where the PDF and PNG go.")] = DEFAULT_OUT_DIR,
    only_same_step: Annotated[
        bool, typer.Option(help="Compare with PII-RADAR at step 7810 only: no final model, no neighbouring steps.")
    ] = False,
    better_arrows: Annotated[
        bool, typer.Option(help="An arrow after both axis labels, pointing the way the values get better.")
    ] = True,
    setting_suffix: Annotated[
        str | None,
        typer.Option(
            help="Name each line by its setting alone plus this text ('×' gives 3×, 10×), under a legend title that "
            "names the parameter. Default: full names."
        ),
    ] = None,
    leave_out: Annotated[
        list[str] | None, typer.Option(help="A setting of the parameter not to draw, such as 5 (repeatable).")
    ] = None,
) -> None:
    """Draw one parameter's precision-recall figure from the saved sweep."""
    if parameter not in radar_ablations.PARAMETERS:
        raise typer.BadParameter(f"{parameter!r} is not one of {radar_ablations.PARAMETERS}")
    if not sweep_path.is_file():
        raise FileNotFoundError(f"No sweep table at {sweep_path}; run notebooks/benchmark_eval_ablations.ipynb first")
    full_sweep = pd.read_csv(sweep_path)
    tag_by_setting = {
        radar_ablations.ABLATION_BY_TAG[tag].setting(parameter): tag
        for tag in radar_ablations.parameter_groups(full_sweep.scrubber).get(parameter, [])
    }
    unknown = sorted(set(leave_out or ()) - set(tag_by_setting))
    if unknown:
        raise typer.BadParameter(f"{unknown} are not settings of {parameter!r}: {sorted(tag_by_setting)}")
    sweep = full_sweep[~full_sweep.scrubber.isin([tag_by_setting[setting] for setting in leave_out or ()])]
    setup_matplotlib()
    scaled = {key: matplotlib.rcParams[key] * font_scale for key in FONT_KEYS}
    with matplotlib.rc_context({**scaled, "savefig.pad_inches": SAVE_PAD_IN}):
        references = (radar_ablations.BASELINE,) if only_same_step else radar_ablations.RADAR_LINES
        band = () if only_same_step else radar_ablations.NOISE_BAND
        figure = radar_ablations.tradeoff_figure(
            sweep, parameter, references=references, band=band, marked_threshold=None, with_title=False,
            better_arrows=better_arrows, setting_suffix=setting_suffix,
        )
        suffixes = (LARGE_TEXT_SUFFIX if font_scale > 1 else "") + (SAME_STEP_SUFFIX if only_same_step else "")
        stem = f"{radar_ablations.PARAMETER_SLUGS[parameter]}{FILE_SUFFIX}{suffixes}"
        paths = write_figures({stem: figure}, out_dir)
    plt.close(figure)
    print("\n".join(str(path.resolve()) for path in paths))


if __name__ == "__main__":
    app()
