# Plotting code adapted from
#  https://github.com/michaelaerni/iclr23-InductiveBiasesHarmlessInterpolation/blob/main/src/plot_util.py
"""Paper figure style (`setup_matplotlib`), heatmap sizing and the scrubbers' display names."""

import math
from collections.abc import Mapping
from types import MappingProxyType

import matplotlib
import matplotlib.colors
import matplotlib.pyplot

TEX_PT_PER_IN = 72.27
DEFAULT_PPI = 300.0  # points per PIXEL! (display in e.g., jupyter)

GOLDEN_RATIO = 0.5 * (1.0 + math.sqrt(5))
SILVER_RATIO = 1.0 + math.sqrt(2)

# Reference font sizes from LaTeX (all in pt)
_FONT_SIZE_MAIN_PT = 9.0
_FONT_SIZE_SMALL_PT = 8.0
_FONT_SIZE_FOOTNOTE_PT = 7.0

FIGURE_WIDTH_ONECOL_PT = 230.0
FIGURE_WIDTH_TWOCOL_PT = 480.0
FIGURE_SIZE_ONECOL_IN = (
    FIGURE_WIDTH_ONECOL_PT / TEX_PT_PER_IN,
    (FIGURE_WIDTH_ONECOL_PT / TEX_PT_PER_IN) / GOLDEN_RATIO,
)
FIGURE_SIZE_TWOCOL_IN = (
    FIGURE_WIDTH_TWOCOL_PT / TEX_PT_PER_IN,
    (FIGURE_WIDTH_TWOCOL_PT / TEX_PT_PER_IN) / SILVER_RATIO,
)

LINE_WIDTH_PT = 1.25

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

# Colormap for count heatmaps.
COUNT_CMAP = "Blues"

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

# Row-scaled heatmap sizing on top of the two-column paper width.
HEATMAP_ROW_HEIGHT_IN = 0.3
HEATMAP_HEIGHT_PADDING_IN = 0.6


def heatmap_figsize(n_rows: int) -> tuple[float, float]:
    """Two-column width, height scaled to the number of heatmap rows."""
    width, base_height = FIGURE_SIZE_TWOCOL_IN
    return width, max(
        base_height, HEATMAP_ROW_HEIGHT_IN * n_rows + HEATMAP_HEIGHT_PADDING_IN
    )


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

