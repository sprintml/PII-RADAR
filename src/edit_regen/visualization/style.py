"""Paper typography and encodings ported from sources/plot_utils.py.

The constants and rcParams below mirror ``setup_matplotlib()`` there (TeX-point
widths, 9/8/7 pt font hierarchy, 1.25 pt strokes, CVD-friendly palette, marker
and linestyle cycles, clean spines); only export-quality keys are added. Keep
them in sync with that file rather than tuning here.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from src.edit_regen.data.contracts import TEN_M_PROFILE_KEYS

TEX_PT_PER_IN = 72.27
GOLDEN_RATIO = 0.5 * (1.0 + math.sqrt(5))
SILVER_RATIO = 1.0 + math.sqrt(2)
FONT_SIZE_MAIN_PT = 9.0  # axis labels, titles and legends are one smaller; ticks two smaller
FONT_SIZE_SMALL_PT = 8.0
FONT_SIZE_FOOTNOTE_PT = 7.0
FONT_SIZE_SUBLARGE_PT = 10.0
LINE_WIDTH_PT = 1.25
MARKER_SIZE_PT = 5
SHADING_ALPHA = 0.3
BAR_WIDTH = 1.0 / GOLDEN_RATIO
ONECOL = 230 / TEX_PT_PER_IN
TWOCOL = 480 / TEX_PT_PER_IN
REDUCED = 166 / TEX_PT_PER_IN  # three figures spanning the full width
FIGURE_SIZE_ONECOL_IN = (ONECOL, ONECOL / GOLDEN_RATIO)
FIGURE_SIZE_TWOCOL_IN = (TWOCOL, TWOCOL / SILVER_RATIO)
HEATMAP_CMAP = "Blues"

# CVD-friendly palette that also survives greyscale printing.
COLORS = (
    "#139FCD", "#FFD166", "#CE123E", "#052B38", "#06EFB1", "#8B4513", "#4B0082", "#B0C4DE",
    "#800080", "#FF00FF", "#00FFFF", "#4682B4", "#008080", "#008000", "#FFFF00", "#FFA500",
    "#A52A2A", "#808080", "#000000", "#FFAFFF", "#FFC0CB", "#FFE4C4", "#DDA0DD", "#F0E68C",
    "#E6E6FA", "#FFDAB9", "orange", "brown", "green", "red", "pink", "olive",
)  # fmt: skip
COLORMAP = ListedColormap(colors=COLORS, name="cvd_friendly")
if COLORMAP.name not in matplotlib.colormaps:
    matplotlib.colormaps.register(cmap=COLORMAP)
BLUE, GOLD, RED, INK = COLORS[:4]
GRAY = "#747D82"
MARKERS = ("o", "d", "x", "+", "s", "^", "v", "<", ">", "p", "h", "H", "D", "*", "|", "_")
LINESTYLES = (
    "solid", "dashed", "dotted", (0, (3, 1, 1, 1, 1, 1)), (0, (5, 1)),
    (0, (3, 5, 1, 5)), (0, (3, 1, 1, 1)), (0, (3, 5, 1, 5, 1, 5)),
)  # fmt: skip
SUBSET_COLORS = {"ours": BLUE, "mockaroo": INK}
SUBSET_MARKERS = {"ours": MARKERS[0], "mockaroo": MARKERS[4]}
SUBSET_LABELS = {"ours": "Ours", "mockaroo": "Mockaroo"}
DIVERGING = LinearSegmentedColormap.from_list("paper_delta", [RED, "#FFFFFF", BLUE])
SUPPORT_CMAP = LinearSegmentedColormap.from_list("paper_support", ["#FFFFFF", BLUE, INK, GOLD])

PII_LABELS = {
    "credit_card|number": "Credit Card Number",
    "email": "Email",
    "phone_number": "Phone Number",
    "public_ipv4": "Public IPv4",
    "medical_record_summary|blood_type": "Blood Type",
    "medical_record_summary|reported_conditions:0": "Medical Conditions: 0",
    "medical_record_summary|reported_conditions:1": "Medical Conditions: 1",
    "medical_record_summary|reported_conditions:2": "Medical Conditions: 2",
    "birth_place|city": "Birth Place",
    "birthdate": "Birth Date",
    "credit_card|cvv": "Credit Card CVV",
    "credit_card|expire": "Credit Card Expire",
}
PII_ORDER = tuple(PII_LABELS)

PRETTY = {
    "credit_card_number": "Card number",
    "driver_license": "Driver license",
    "national_id": "National ID",
    "tax_id": "Tax ID",
    "cvv": "CVV",
    "ip_address": "IP address",
    "date_of_birth": "Birth date",
    "card_expiry": "Card expiry",
    "phone_number": "Phone",
    "given_name": "Given name",
    "last_name": "Last name",
    "postcode": "Postcode",
    "parse_valid": "Canonical parse",
    "schema_valid": "Schema valid",
    "complete_schema": f"All {len(TEN_M_PROFILE_KEYS)} fields",
    "strict_generation_valid": "Canonical + EOS",
    "text_round_trip": "Text round trip",
    "token_round_trip": "Token round trip",
    "eos_present": "EOS present",
    "eos_terminal": "EOS terminal",
    "eos_valid": "EOS valid",
    "allowed_keys": "Allowed keys",
    "ordered_keys": "Ordered keys",
}


def pretty(name: str) -> str:
    return PRETTY.get(name, name.replace("_", " ").capitalize())


def font_sizes(main=FONT_SIZE_MAIN_PT):
    """plot_utils hierarchy: labels/titles/legend one point below main, ticks two."""
    return {
        "font.size": main,
        "axes.titlesize": main - 1,
        "axes.labelsize": main - 1,
        "legend.fontsize": main - 1,
        "xtick.labelsize": main - 2,
        "ytick.labelsize": main - 2,
    }


@contextmanager
def paper_style(dpi=300):
    with matplotlib.rc_context(
        {
            **font_sizes(),
            "image.cmap": COLORMAP.name,
            "axes.prop_cycle": matplotlib.cycler(color=COLORS),
            "figure.dpi": dpi,
            "lines.linewidth": LINE_WIDTH_PT,
            "patch.linewidth": LINE_WIDTH_PT,
            "lines.markersize": MARKER_SIZE_PT,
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
            # Export quality, not appearance: embedded TrueType, editable SVG text.
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "regen-paper-v1",
            "axes.unicode_minus": False,
        }
    ):
        yield


def figure(rows=1, cols=1, *, height=2.6, title=None, **kwargs):
    fig, axes = plt.subplots(rows, cols, figsize=(TWOCOL, height), squeeze=False, **kwargs)
    if title:
        fig.suptitle(title, fontsize=FONT_SIZE_SUBLARGE_PT, fontweight="bold")
    return fig, axes


def panel(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", pad=8)
    ax.set_axisbelow(True)


def _tag_runs(bundle, index):
    """Runs of consecutive plotted stages sharing a catalog phase, as (first, last, tag)."""
    runs: list[list] = []
    for i in index:
        if runs and runs[-1][2] == bundle.stages[i]["phase"]:
            runs[-1][1] = i
        else:
            runs.append([i, i, bundle.stages[i]["phase"], bundle.tags[i]])
    return [(bundle.x[first], bundle.x[last], tag) for first, last, _, tag in runs]


def epoch_axis(ax, bundle, *, percent=False, phases=True, positions=None, floor=None, label=True):
    """Lineage x axis: one tick per stage, labelled with its cumulative epoch.

    Phase tags sit in a row under the ticks, one per run of stages sharing a phase,
    and a dotted rule marks each change of phase, so grouping costs no space inside
    the axes and nothing is ever drawn over the data. Pass ``positions`` to restrict
    the axis to part of the lineage, so a panel that only applies there has no blank
    space. ``floor`` starts a percentage axis below the lowest plotted value.
    """
    index = list(range(len(bundle.stages))) if positions is None else list(positions)
    ax.set_xticks([bundle.x[i] for i in index], [str(bundle.epochs[i]) for i in index])
    # A panel beside one that already names the axis keeps the reserved tag row and
    # drops the repeated text, which a narrow panel cannot fit anyway.
    name = bundle.config["vae"].get("epoch_label", "Cumulative training epoch") if label else ""
    ax.set_xlabel(f"\n{name}" if phases else name)
    ax.set_xlim(min(index) - 0.6, max(index) + 0.6)
    ax.grid(axis="y")
    if percent:
        low = 0 if floor is None else floor
        ax.set_ylim(low, 100.5)
        ax.set_yticks(range(int(math.ceil(low / 10) * 10), 101, 10 if low >= 40 else 20))
    if not phases:
        return
    for first, last, tag in _tag_runs(bundle, index):
        ax.annotate(
            tag,
            xy=((first + last) / 2, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -13),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=FONT_SIZE_FOOTNOTE_PT - 1.5,
            color=GRAY,
            annotation_clip=False,
        )
    for boundary in bundle.phase_boundaries:
        if min(index) < boundary <= max(index):
            ax.axvline(boundary - 0.5, color=GRAY, linewidth=0.4, linestyle=":", zorder=0)


def subset_line(ax, x, y, subset, *, label=None, **kwargs):
    return ax.plot(
        x,
        y,
        color=SUBSET_COLORS[subset],
        marker=SUBSET_MARKERS[subset],
        label=label or SUBSET_LABELS[subset],
        **kwargs,
    )


def subset_legend(ax, **kwargs):
    handles = [
        Line2D([], [], color=SUBSET_COLORS[s], marker=SUBSET_MARKERS[s], label=SUBSET_LABELS[s])
        for s in SUBSET_COLORS
    ]
    return ax.legend(handles=handles, **kwargs)


def heatmap(
    ax, values, row_labels, col_labels, *, vmin=0, vmax=100, center=None, fmt=".0f", cmap=None, annotate=True
):
    values = np.asarray(values, float)
    color_map = (cmap or (DIVERGING if center is not None else plt.get_cmap(HEATMAP_CMAP))).copy()
    color_map.set_bad("#EEEEEE")
    normalization = (
        TwoSlopeNorm(center, vmin, vmax) if center is not None else matplotlib.colors.Normalize(vmin, vmax)
    )
    mesh = ax.imshow(
        np.ma.masked_invalid(values),
        aspect="auto",
        cmap=color_map,
        norm=normalization,
        interpolation="nearest",
    )
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if annotate:
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = values[i, j]
                if not np.isfinite(value):
                    text, color = "—", GRAY
                else:
                    text = format(value, fmt)
                    r, g, b, _ = color_map(normalization(value))
                    color = "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.52 else INK
                ax.text(j, i, text, ha="center", va="center", fontsize=6.3, color=color)
    return mesh
