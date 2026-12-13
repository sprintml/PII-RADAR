# Plotting code adapted from
#  https://github.com/michaelaerni/iclr23-InductiveBiasesHarmlessInterpolation/blob/main/src/plot_util.py

import math
from collections.abc import Mapping
from types import MappingProxyType

import matplotlib
import matplotlib.colors
import matplotlib.pyplot
import numpy
import pandas
import seaborn

TEX_PT_PER_IN = 72.27
DEFAULT_PPI = 300.0  # points per PIXEL! (display in e.g., jupyter)

GOLDEN_RATIO = 0.5 * (1.0 + math.sqrt(5))
SILVER_RATIO = 1.0 + math.sqrt(2)

# Reference font sizes from LaTeX (all in pt)
_FONT_SIZE_MAIN_PT = 9.0
_FONT_SIZE_SMALL_PT = 8.0
_FONT_SIZE_FOOTNOTE_PT = 7.0

FIGURE_WIDTH_ONECOL_IN = 230.0 / TEX_PT_PER_IN
FIGURE_WIDTH_TWOCOL_IN = 480.0 / TEX_PT_PER_IN
FIGURE_SIZE_ONECOL_IN = (FIGURE_WIDTH_ONECOL_IN, FIGURE_WIDTH_ONECOL_IN / GOLDEN_RATIO)
FIGURE_SIZE_TWOCOL_IN = (FIGURE_WIDTH_TWOCOL_IN, FIGURE_WIDTH_TWOCOL_IN / SILVER_RATIO)
# The text width of the ICLR template (5.5 in), for figures that span the whole page.
FIGURE_WIDTH_ICLR_IN = 397.48 / TEX_PT_PER_IN

LINE_WIDTH_PT = 1.25

# The unscrubbed / reference series. No colour in `COLORS_LIST` is red.
BASELINE_COLOR = "#CE123E"

# The outcome of a replaced span, as in the PII-RADAR paper figure: a placeholder holds no value, so it is grey;
# an invalid value is a failure, so it is red (a darker red than `BASELINE_COLOR`, which never shares its figure).
PLACEHOLDER_COLOR = "#BDBDBD"
INVALID_COLOR = "#C62828"

# Qualitative hues, successive entries far apart. Okabe–Ito and Tol mixed in; no reds.
COLORS_LIST = (
    "#139FCD",
    "#E69F00",
    "#009E73",
    "#8338EC",
    "#FFD166",
    "#052B38",
    "#06EFB1",
    "#CC79A7",
    "#0072B2",
    "#FF8C42",
    "#2D6A4F",
    "#56B4E9",
    "#332288",
    "#A6761D",
    "#44AA99",
    "#F0E442",
    "#AA4499",
    "#88CCEE",
    "#999933",
    "#666666",
)

DEFAULT_COLORMAP = matplotlib.colors.ListedColormap(colors=COLORS_LIST, name="cvd_friendly")

# Heatmap colormaps for 0-1 rates: higher is better, or reversed.
RATE_CMAP = "RdYlGn"
RATE_CMAP_REVERSED = "RdYlGn_r"

# Scrubbers shown in the evaluation notebooks, in table order, with their display names. A scrubber absent here
# (presidio at t=0, ...) is dropped from the tables; `presidio_t07` is the presidio configuration we report.
FANCY_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "presidio_t07": "Presidio",
        "piiranha": "Piiranha",
        "privacy_filter": "OPF",
        "openpipe_radar": "OpenPipe",
        "privasis_cleaner_replace": "Privasis Cl. 0.6B",
        "privasis_cleaner_4b_replace": "Privasis Cl. 4B",
        "anonymizer_4b": "Anonymizer 4B",
        "gemma4_e4b_replace": "Gemma 4 E4B",
        "qwen38_27b_replace": "Qwen3.8 27B",
        "pii_radar": "PII-RADAR (ours)",
        "radar_benchmaxx_v2pool": "PII-RADAR (benchmaxx)",
        "pii_radar_multipersonal": "PII-RADAR (multiperson)",
        "radar_qwen3_4b_full": "PII-RADAR-4B",
        "radar_qwen3_4b_full_int8": "PII-RADAR-4B (int8)",
        "radar_qwen3_4b_full_nf4": "PII-RADAR-4B (nf4)",
    }
)

# One stable hue per scrubber tag, so a system keeps its colour across figures. Drawn from `COLORS_LIST` minus the
# pale entries (#FFD166, #06EFB1, #F0E442) that a thin line on a white panel does not carry; families share a hue
# (Privasis orange/brown, Anonymizer pink to indigo by size, OpenPipe cyan for both instruction modes) and `gold` --
# the benchmarks' own values -- keeps the baseline red. A figure over tags missing here falls back to its own cycle.
COLOR_BY_SCRUBBER: Mapping[str, str] = MappingProxyType(
    {
        "presidio": "#56B4E9",
        "presidio_t07": "#56B4E9",
        "piiranha": "#44AA99",
        "privacy_filter": "#999933",
        "pplx": "#666666",
        "openpipe": "#139FCD",
        "openpipe_radar": "#139FCD",
        "privasis_cleaner": "#009E73",
        "privasis_cleaner_4b": "#A6761D",
        "privasis_cleaner_replace": "#E69F00",
        "privasis_cleaner_4b_replace": "#A6761D",
        "anonymizer_0_6b": "#CC79A7",
        "anonymizer_1_7b": "#8338EC",
        "anonymizer_4b": "#332288",
        "radar_lora_2x": "#AA4499",
        "radar_final": "#882255",
        "pii_radar": "#D81B60",
        "radar_benchmaxx_stop7810": "#FF8C42",
        "radar_benchmaxx_v2pool": "#118AB2",
        "pii_radar_multipersonal": "#6A994E",
        "radar_qwen3_4b_full": "#9B5DE5",
        "radar_qwen3_4b_full_int8": "#7B2CBF",
        "radar_qwen3_4b_full_nf4": "#C77DFF",
        "gemma4_e4b": "#0072B2",
        "gemma4_e4b_replace": "#0072B2",
        "qwen38_27b": "#2D6A4F",
        "qwen38_27b_replace": "#2D6A4F",
        "gold": BASELINE_COLOR,
    }
)


# Benchmark rows keyed by the `(dataset, data_type)` pair the eval frames carry; variants stay in the label so
# the LaTeX tables can drop the separate `data_type` column.
FANCY_DATASET_NAMES: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("nemotron", "test"): "Nemotron-PII",
        ("privasis_zero", "hard"): "Privasis-Zero (hard)",
        ("privasis_zero", "vanilla"): "Privasis-Zero (vanilla)",
        ("pii_masking_300k", "validation"): "pii-masking-300k",
        ("spy", "legal"): "SPY (legal)",
        ("spy", "medical"): "SPY (medical)",
        ("redact", "full"): "REDACT",
        ("finer", "test"): "FiNER-139",
    }
)

# Dotted grey reference lines.
REFERENCE_LINE_STYLE: Mapping[str, object] = MappingProxyType({"color": "gray", "lw": 1.0, "ls": ":"})

# Row-scaled heatmap sizing on top of the two-column paper width.
HEATMAP_ROW_HEIGHT_IN = 0.3
HEATMAP_HEIGHT_PADDING_IN = 0.6


def setup_seaborn() -> None:
    """Whitegrid seaborn theme for interactive EDA notebooks; alternative to `setup_matplotlib`."""
    seaborn.set_theme(style="whitegrid", context="notebook")


def annotated_heatmap(
    data: pandas.DataFrame,
    *,
    title: str,
    cbar_label: str,
    fmt: str = ".2f",
    cmap: str = RATE_CMAP,
    vmin: float | None = 0.0,
    vmax: float | None = 1.0,
    xlabel: str = "",
    ylabel: str = "",
    mask_upper_triangle: bool = False,
    annot: pandas.DataFrame | None = None,
) -> None:
    """Annotated heatmap at two-column width, its height scaled to the rows, rendered immediately (for notebooks).

    `annot` replaces the numeric annotations with preformatted strings of the same shape (a value plus a marker).
    """
    mask = numpy.triu(numpy.ones(data.shape, dtype=bool), k=0) if mask_upper_triangle else None
    width, base_height = FIGURE_SIZE_TWOCOL_IN
    height = max(base_height, HEATMAP_ROW_HEIGHT_IN * len(data) + HEATMAP_HEIGHT_PADDING_IN)
    _fig, ax = matplotlib.pyplot.subplots(figsize=(width, height))
    seaborn.heatmap(
        data,
        annot=True if annot is None else annot.to_numpy(),
        fmt=fmt if annot is None else "",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        mask=mask,
        ax=ax,
        cbar_kws={"label": cbar_label},
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    matplotlib.pyplot.show()


def setup_matplotlib():
    matplotlib.pyplot.rcdefaults()

    matplotlib.colormaps.register(cmap=DEFAULT_COLORMAP, force=True)

    matplotlib.rcParams.update(
        {
            "image.cmap": DEFAULT_COLORMAP.name,
            "axes.prop_cycle": matplotlib.rcsetup.cycler("color", DEFAULT_COLORMAP.colors),
            "font.size": _FONT_SIZE_MAIN_PT,
            "figure.dpi": DEFAULT_PPI,
            # Axis labels, titles (if any) and legend labels are one smaller than main text
            "axes.titlesize": _FONT_SIZE_SMALL_PT,
            "axes.labelsize": _FONT_SIZE_SMALL_PT,
            "legend.fontsize": _FONT_SIZE_SMALL_PT,
            # Ticks are two smaller than main text
            "xtick.labelsize": _FONT_SIZE_FOOTNOTE_PT,
            "ytick.labelsize": _FONT_SIZE_FOOTNOTE_PT,
            "lines.linewidth": LINE_WIDTH_PT,
            "patch.linewidth": LINE_WIDTH_PT,
            "lines.markersize": 5,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.borderpad": 0.1,
            "legend.borderaxespad": 0.2,
            "legend.labelspacing": 0.2,
            "legend.columnspacing": 1.0,
            "legend.handletextpad": 0.5,
            "legend.loc": "center",
            "savefig.dpi": "figure",
            "savefig.pad_inches": 0.0,
            "savefig.transparent": True,
            "figure.constrained_layout.use": True,
            "figure.figsize": FIGURE_SIZE_ONECOL_IN,
            "grid.color": "#c0c0c0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.25,
            "grid.alpha": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
        }
    )
