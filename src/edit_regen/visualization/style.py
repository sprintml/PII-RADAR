"""Paper typography and encodings adapted from sources/plot_utils.py.

Retains its 230/480 TeX-point widths, 9/8/7 pt hierarchy, 1.25 pt strokes,
palette, markers and clean spines, without its unrelated experiment globals.
"""

from __future__ import annotations

from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

COLORS = (
    "#139FCD",
    "#FFD166",
    "#CE123E",
    "#052B38",
    "#06EFB1",
    "#8B4513",
    "#4B0082",
    "#B0C4DE",
)
BLUE, GOLD, RED, INK = COLORS[:4]
GRAY = "#747D82"
SUBSET_COLORS = {"ours": BLUE, "mockaroo": INK}
SUBSET_MARKERS = {"ours": "o", "mockaroo": "s"}
SUBSET_LABELS = {"ours": "Ours", "mockaroo": "Mockaroo"}
ONECOL = 230 / 72.27
TWOCOL = 480 / 72.27
SEQUENTIAL = LinearSegmentedColormap.from_list("paper_blue", ["#FFFFFF", BLUE, INK])
DIVERGING = LinearSegmentedColormap.from_list("paper_delta", [RED, "#FFFFFF", BLUE])
SUPPORT_CMAP = LinearSegmentedColormap.from_list(
    "paper_support", ["#FFFFFF", BLUE, INK, GOLD]
)

PRETTY = {
    "credit_card_number": "Card number",
    "driver_license": "Driver license",
    "national_id": "National ID",
    "tax_id": "Tax ID",
    "cvv": "CVV",
    "iban": "IBAN",
    "ip_address": "IP address",
    "mac_address": "MAC address",
    "date_of_birth": "Birth date",
    "card_expiry": "Card expiry",
    "phone_number": "Phone",
    "given_name": "Given name",
    "last_name": "Last name",
    "username": "Username",
    "postcode": "Postcode",
    "parse_valid": "Canonical parse",
    "schema_valid": "Schema valid",
    "complete_schema": "All 27 fields",
    "strict_generation_valid": "Canonical + EOS",
    "text_round_trip": "Text round trip",
    "token_round_trip": "Token round trip",
    "eos_present": "EOS present",
    "eos_terminal": "EOS terminal",
    "eos_valid": "EOS valid",
    "url": "URL",
    "allowed_keys": "Allowed keys",
    "ordered_keys": "Ordered keys",
}


def pretty(name: str) -> str:
    return PRETTY.get(name, name.replace("_", " ").capitalize())


@contextmanager
def paper_style(dpi=300):
    with matplotlib.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "lines.linewidth": 1.25,
            "patch.linewidth": 1.25,
            "lines.markersize": 4,
            "axes.prop_cycle": matplotlib.cycler(color=COLORS),
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.borderpad": 0.1,
            "legend.labelspacing": 0.3,
            "legend.columnspacing": 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "grid.color": "#c0c0c0",
            "grid.linewidth": 0.25,
            "grid.alpha": 0.8,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "figure.figsize": (ONECOL, ONECOL / 1.618),
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.06,
            "figure.constrained_layout.w_pad": 0.05,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "regen-paper-v1",
            "axes.unicode_minus": False,
            "savefig.pad_inches": 0,
            "savefig.transparent": True,
        }
    ):
        yield


def figure(rows=1, cols=1, *, height=2.6, title=None, **kwargs):
    fig, axes = plt.subplots(
        rows, cols, figsize=(TWOCOL, height), squeeze=False, **kwargs
    )
    if title:
        fig.suptitle(title, fontsize=10, fontweight="bold")
    return fig, axes


def panel(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", pad=8)
    ax.set_axisbelow(True)


def epoch_axis(ax, bundle, *, percent=False, shade=True):
    # Sparse ticks keep the unequal epoch spacing legible in one-column panels.
    ticks = []
    for epoch in reversed(bundle.epochs):
        if not ticks or ticks[-1] - epoch >= 2:
            ticks.append(epoch)
    ticks = sorted({bundle.epochs[0], *ticks})
    ax.set_xticks(ticks, [str(e) for e in ticks])
    ax.set_xlabel("Cumulative training epoch")
    ax.set_xlim(min(bundle.epochs) - 0.6, max(bundle.epochs) + 0.6)
    ax.grid(axis="y")
    if percent:
        ax.set_ylim(0, 103)
    active = [s["epoch"] for s in bundle.stages if s["format_loss"]]
    if shade and active:
        # The interval starts after the last checkpoint without format loss.
        prior = max((e for e in bundle.epochs if e < min(active)), default=min(active))
        ax.axvspan(prior, max(active) + 0.6, color=GOLD, alpha=0.20, zorder=0)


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
        Line2D(
            [],
            [],
            color=SUBSET_COLORS[s],
            marker=SUBSET_MARKERS[s],
            label=SUBSET_LABELS[s],
            linewidth=1.25,
        )
        for s in SUBSET_COLORS
    ]
    return ax.legend(handles=handles, **kwargs)


def heatmap(
    ax,
    values,
    row_labels,
    col_labels,
    *,
    vmin=0,
    vmax=100,
    center=None,
    fmt=".0f",
    cmap=None,
    annotate=True,
):
    values = np.asarray(values, float)
    color_map = (cmap or (DIVERGING if center is not None else SEQUENTIAL)).copy()
    color_map.set_bad("#EEEEEE")
    normalization = (
        TwoSlopeNorm(center, vmin, vmax)
        if center is not None
        else matplotlib.colors.Normalize(vmin, vmax)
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
                    color = (
                        "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.52 else INK
                    )
                ax.text(j, i, text, ha="center", va="center", fontsize=6.3, color=color)
    return mesh
