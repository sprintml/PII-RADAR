# Plotting code adapted from
#  https://github.com/michaelaerni/iclr23-InductiveBiasesHarmlessInterpolation/blob/main/src/plot_util.py

import math
from collections.abc import Mapping
from types import MappingProxyType

import matplotlib
import matplotlib.colors
import matplotlib.container
import matplotlib.patches
import matplotlib.pyplot
import numpy
import pandas
import seaborn

TEX_PT_PER_IN = 72.27
DEFAULT_PPI = 300.0  # points per PIXEL! (display in e.g., jupyter)
PT_PER_BP = 803.0 / 800.0  # big point to point

GOLDEN_RATIO = 0.5 * (1.0 + math.sqrt(5))
SILVER_RATIO = 1.0 + math.sqrt(2)

# Reference font sizes from LaTeX (all in pt)
_FONT_SIZE_MAIN_PT = 9.0
_FONT_SIZE_SMALL_PT = 8.0
_FONT_SIZE_FOOTNOTE_PT = 7.0
_FONT_SIZE_LARGE_PT = 10.95

FIGURE_WIDTH_ONECOL_PT = 230.0
FIGURE_WIDTH_TWOCOL_PT = 480.0
FIGURE_WIDTH_REDUCED_PT = 166.0  # three figures spanning full width
# The text width of the ICLR template (5.5 in), for figures that span the whole page.
FIGURE_WIDTH_ICLR_PT = 397.48
FIGURE_SIZE_ONECOL_IN = (
    FIGURE_WIDTH_ONECOL_PT / TEX_PT_PER_IN,
    (FIGURE_WIDTH_ONECOL_PT / TEX_PT_PER_IN) / GOLDEN_RATIO,
)
FIGURE_SIZE_TWOCOL_IN = (
    FIGURE_WIDTH_TWOCOL_PT / TEX_PT_PER_IN,
    (FIGURE_WIDTH_TWOCOL_PT / TEX_PT_PER_IN) / SILVER_RATIO,
)
FIGURE_WIDTH_ICLR_IN = FIGURE_WIDTH_ICLR_PT / TEX_PT_PER_IN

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

DEFAULT_COLORMAP = matplotlib.colors.ListedColormap(
    colors=COLORS_LIST, name="cvd_friendly"
)

# COLOR_BLUE, COLOR_ORANGE, COLOR_GREEN, COLOR_PURPLE = COLORS_LIST[:4]
# COLOR_GREY = COLORS_LIST[-1]


# Accent color for single-hue EDA bar / box plots.
ACCENT_COLOR = "#31688e"

# Heatmap colormaps: EDA count/share, 0-1 rates (higher is better, or reversed), unbounded counts.
EDA_HEATMAP_CMAP = "mako_r"
RATE_CMAP = "RdYlGn"
RATE_CMAP_REVERSED = "RdYlGn_r"
COUNT_CMAP = "Blues"

PRIVASIS_CONFIG_PALETTE: Mapping[str, str] = MappingProxyType(
    {"corpus": "#4477aa", "vanilla": "#ee7733", "hard": "#cc3311"}
)

# Scrubbers shown in the evaluation notebooks, in table order, with their display names. A scrubber absent here
# (presidio at t=0, ...) is dropped from the tables; `presidio_t07` is the presidio configuration we report.
FANCY_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "presidio_t07": "Presidio",
        "piiranha": "Piiranha",
        "privacy_filter": "OPF",
        # "openpipe": "OpenPipe",
        # "pplx": "Perplexity PII Masking",
        "openpipe_radar": "OpenPipe",
        "privasis_cleaner_replace": "Privasis Cl. 0.6B",
        "privasis_cleaner_4b_replace": "Privasis Cl. 4B",
        # "anonymizer_0_6b": "Anonymizer 0.6B",
        # "anonymizer_1_7b": "Anonymizer 1.7B",
        "anonymizer_4b": "Anonymizer 4B",
        # "gemma4_e4b": "Gemma 4 E4B",
        # "qwen38_27b": "Qwen3.8 27B",
        "gemma4_e4b_replace": "Gemma 4 E4B",
        "qwen38_27b_replace": "Qwen3.8 27B",
        "pii_radar": "PII-RADAR (ours)",
        # "radar_benchmaxx_stop7810": "PII-RADAR (benchmaxx, step 7810)",
        "radar_benchmaxx_v2pool": "PII-RADAR (benchmaxx)",
        "pii_radar_multipersonal": "PII-RADAR (multiperson)",
        "radar_qwen3_4b_full": "PII-RADAR-4B",
        "radar_qwen3_4b_full_int8": "PII-RADAR-4B (int8)",
        "radar_qwen3_4b_full_nf4": "PII-RADAR-4B (nf4)",
        # "radar_final": "RADAR (final)",
        # "radar_lora_2x": "RADAR (LoRA 2x)",
        # "radar_ip_gurom": "PII-RADAR IP GUROM",
        # "radar_lora64": "PII-RADAR",
        # "radar_text": "PII-RADAR (radar_text_mult_ip_10)",
        # "radar": "PII-RADAR",
        # "radar_lora_eq": "PII-RADAR (LoRA eq)",
        # "radar_lora_full": "PII-RADAR (LoRA full)",
        # "radar_lora8": "PII-RADAR (LoRA r8)",
        # "radar_lora8_2x": "PII-RADAR (LoRA r8, 2x edit)",
        # "radar_lora8_10x": "PII-RADAR (LoRA r8, 10x edit)",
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

# Dotted grey reference lines and the dashed black chance diagonal in ROC plots.
REFERENCE_LINE_STYLE: Mapping[str, object] = MappingProxyType(
    {"color": "gray", "lw": 1.0, "ls": ":"}
)
CHANCE_LINE_STYLE: Mapping[str, object] = MappingProxyType(
    {"color": "black", "lw": 1.0, "ls": "--"}
)

# Row-scaled heatmap sizing on top of the two-column paper width.
HEATMAP_ROW_HEIGHT_IN = 0.3
HEATMAP_HEIGHT_PADDING_IN = 0.6

# Interactive-notebook (EDA) figure sizes, deliberately larger than the paper sizes above.
EDA_BARH_WIDTH_IN = 8.0
EDA_BARH_ROW_HEIGHT_IN = 0.35
EDA_BARH_ROW_HEIGHT_COMPACT_IN = 0.28
EDA_BARH_HEIGHT_PADDING_IN = 1.0

# Small-print sizes inside crowded EDA figures.
EDA_ANNOT_FONT_PT = 7.0
EDA_TICK_LABEL_PT = 8.0
EDA_BOX_LINEWIDTH_PT = 0.8


def setup_seaborn() -> None:
    """Whitegrid seaborn theme for interactive EDA notebooks; alternative to `setup_matplotlib`."""
    seaborn.set_theme(style="whitegrid", context="notebook")


def heatmap_figsize(n_rows: int) -> tuple[float, float]:
    """Two-column width, height scaled to the number of heatmap rows."""
    width, base_height = FIGURE_SIZE_TWOCOL_IN
    return width, max(
        base_height, HEATMAP_ROW_HEIGHT_IN * n_rows + HEATMAP_HEIGHT_PADDING_IN
    )


def barh_figsize(
    n_rows: int, *, row_height: float = EDA_BARH_ROW_HEIGHT_IN
) -> tuple[float, float]:
    """EDA horizontal-bar figure size, height scaled to the number of bars."""
    return EDA_BARH_WIDTH_IN, row_height * n_rows + EDA_BARH_HEIGHT_PADDING_IN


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
    """Annotated heatmap at `heatmap_figsize`, rendered immediately (for notebook use).

    `annot` replaces the numeric annotations with preformatted strings of the same shape (a value plus a marker).
    """
    mask = (
        numpy.triu(numpy.ones(data.shape, dtype=bool), k=0)
        if mask_upper_triangle
        else None
    )
    _fig, ax = matplotlib.pyplot.subplots(figsize=heatmap_figsize(len(data)))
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
            "axes.prop_cycle": matplotlib.rcsetup.cycler(
                "color", DEFAULT_COLORMAP.colors
            ),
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

