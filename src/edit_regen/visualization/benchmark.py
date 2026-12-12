"""The scrubbers' benchmark: speed against detection, and the shape of what the rewriters put in.

The input boundary is the frames pii_masker's notebooks export (Bartek's
``notebooks/benchmark_eval.ipynb`` and ``benchmark_shape_eval.ipynb``): one row
per scrubber of throughput and detection scores, and per rewriter the outcome of
its replaced spans and the rank-frequency of its replacement values. Nothing is
re-inferred. ``kind: cost_frontier`` draws throughput against one detection
score, the prior methods' Pareto frontier shaded; ``kind: replacement_shape``
draws, per rewriter, the share of valid, invalid and placeholder replacements
beside the share its ten most common values take.
"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.transforms import blended_transform_factory

from .data import LiveFiles
from .methods import METHOD_COLORS, marker, method_legend, star
from .panels import legend
from .paper import Kind, PaperPlot, plot_kind
from .style import COLORS, REFERENCE_COLOR, TEX_PT_PER_IN, PaperStyle, label

# The notebook's scrubber names that the rate file knows by another.
STRATEGIES = {"presidio_t07": "presidio", "privasis_cleaner_replace": "privasis",
              "privasis_cleaner_4b_replace": "privasis_cleaner_4b"}  # fmt: skip
FRONTIER_LINE = {"color": "0.45", "linewidth": 1.0, "linestyle": (0, (3, 2))}
# The rewriters of the shape figure, top to bottom: OpenPipe just above PII-RADAR, the two partly
# valid rewriters next to each other, and the original values ("gold") last, behind a rule.
GOLD = "gold"
ROWS = ["privasis_cleaner_replace", "privasis_cleaner_4b_replace", "anonymizer_4b", "openpipe_regen",
        "regen_new_better", GOLD]  # fmt: skip
NAMES = {"openpipe_regen": "OpenPipe", "privasis_cleaner_replace": "Privasis Cl. 0.6B",
         "privasis_cleaner_4b_replace": "Privasis Cl. 4B", "anonymizer_4b": "Anonymizer 4B",
         "regen_new_better": "PII-RADAR", GOLD: "Ground Truth"}  # fmt: skip
SHAPE_COLORS = {"openpipe_regen": "#139FCD", "privasis_cleaner_replace": "#E69F00",
                "privasis_cleaner_4b_replace": "#A6761D", "anonymizer_4b": "#332288",
                "regen_new_better": "#D81B60", GOLD: "#CE123E"}  # fmt: skip
OUTCOMES = {"placeholder": ("Placeholder", "#BDBDBD"), "invalid": ("Invalid", "#C62828"), "valid": ("Valid", "#009E73")}
HIGHLIGHT_ROW = "#F3E7CF"
# The shape figure's bar height and its value and axis-label font sizes, in both panels.
BAR, VALUE_SIZE, LABEL_SIZE = 0.55, 9.5, 11
# Rank-frequency curves of fewer spans than this are left out, and the top-k share is read at TOP.
MIN_SPANS, TOP = 50, 10


class Reader(LiveFiles):
    """Lazy live-file reader of the exported benchmark frames."""

    def csv(self, path, **options):
        return self.read(path, lambda raw: pd.read_csv(io.BytesIO(raw), **options))


def cost_points(data, *, csv, metric):
    """One row per scrubber: its throughput (``kchars_per_second``) and its ``metric``, as ``score``."""
    frame = data.csv(csv, keep_default_na=False)
    return frame.assign(strategy=frame.scrubber.replace(STRATEGIES), score=frame[metric])


def cost_frontier(ax, points, style, *, ylabel, highlight):
    """Throughput (log x) against the score, ``highlight`` a red star named above it.

    The staircase is the frontier of the prior methods, those no other prior
    method beats on speed and score at once, and the gray region under it
    everything they dominate.
    """
    for _, point in points.iterrows():
        if point.strategy != highlight:
            ax.plot(point.kchars_per_second, point.score,
                    **marker(point.strategy, METHOD_COLORS.get(point.strategy, REFERENCE_COLOR), style))  # fmt: skip
            continue
        star(ax, point.kchars_per_second, point.score, style)
        ax.annotate(label(highlight, style), (point.kchars_per_second, point.score), xytext=(0, 9),
                    textcoords="offset points", ha="center", va="bottom", color=COLORS[2], fontweight="bold",
                    fontsize=style.font_size + 4)  # fmt: skip
    ax.set_xscale("log")
    ax.margins(0.10, 0.10)
    ax.set_ylim(0.5, 1.05)
    # The staircase runs to the panel's edges, so it is drawn once the limits have settled, and they are pinned again.
    (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
    prior = points[points.strategy.ne(highlight)]
    xs, ys = _steps(_frontier(prior), left, bottom)
    ax.plot(xs, ys, zorder=2, **FRONTIER_LINE)
    ax.fill_between(xs, bottom, ys, color="0.88", linewidth=0, zorder=0)
    ax.annotate("Prior-work frontier", (left, ys[0]), xytext=(3, 2), textcoords="offset points", ha="left",
                va="bottom", color="0.4", fontsize=style.font_size - 1, style="italic")  # fmt: skip
    ax.set(xlim=(left, right), ylim=(bottom, top), xlabel="Throughput [kchars / s]", ylabel=ylabel)
    ax.tick_params(which="both", labelsize=style.font_size)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    entries = method_legend(list(prior.strategy), style)
    if style.legend:
        legend(ax, entries, style)
    return entries


def _frontier(prior):
    """The methods no other one beats on speed and score at once, slowest first."""
    beaten = [((prior.kchars_per_second >= p.kchars_per_second) & (prior.score >= p.score)
               & ((prior.kchars_per_second > p.kchars_per_second) | (prior.score > p.score))).any()
              for _, p in prior.iterrows()]  # fmt: skip
    return prior[[not b for b in beaten]].sort_values("kchars_per_second")


def _steps(front, left, bottom):
    """The staircase from the left edge at the best score, stepping down at each frontier point, to ``bottom``."""
    speeds, scores = list(front.kchars_per_second), list(front.score)
    xs, ys = [left], [scores[0]]
    for i, speed in enumerate(speeds):
        xs += [speed, speed]
        ys += [scores[i], scores[i + 1] if i + 1 < len(scores) else bottom]
    return xs, ys


def replacement_shape(data, *, style, outcomes, ranks, highlight):
    """Each rewriter's replaced spans by outcome (left) beside the share its ten commonest values take (right).

    The outcomes diverge from zero: valid to the right, invalid then placeholder
    to the left, so the good share reads as length. The rows are shared, the
    original values last behind a rule, and ``highlight``'s shaded across both.
    """
    table = data.csv(outcomes, index_col="scrubber")
    table = 100 * table.loc[[s for s in ROWS if s in table.index], list(OUTCOMES)].fillna(0.0).iloc[::-1]
    frame = data.csv(ranks)
    frame = frame[(frame.label == "all") & (frame.n >= MIN_SPANS)]
    with style.rc():
        fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(style.width_pt / TEX_PT_PER_IN, style.height_in),
                                          dpi=style.dpi, layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})  # fmt: skip
        _diverging(left, table, highlight)
        share = (frame[frame["rank"] == TOP].set_index("scrubber").cumulative * 100).reindex(table.index)
        _top(right, share, highlight)
        left.tick_params(axis="y", labelsize=10)
        # The outcome key centered over the whole figure rather than over the left panel.
        handles, labels = left.get_legend_handles_labels()
        order = [2, 1, 0]  # Placeholder, Invalid, Valid: left to right as drawn
        fig.legend([handles[i] for i in order], [labels[i] for i in order], ncol=3, loc="outside upper center",
                   fontsize=10, handlelength=1.0, columnspacing=1.2)  # fmt: skip
        right.tick_params(axis="y", labelleft=False)
        right.xaxis.label.set_va("top")
        right.xaxis.set_label_coords(0.47, -0.2)  # level with the two labels of the left panel
        # The highlighted row shaded across both panels, so the right panel reads as good too.
        row = list(table.index).index(highlight)
        for ax in (left, right):
            ax.axhspan(row - 0.5, row + 0.5, color=HIGHLIGHT_ROW, linewidth=0, zorder=0)
    return PaperPlot(fig, [left, right], table.join(share.rename("top_share")).reset_index(), {}, style)


def _diverging(ax, table, highlight):
    """Each row's valid share to the right of zero, its invalid then placeholder shares to the left."""
    rows = range(len(table))
    ax.barh(rows, table.valid, height=BAR, color=OUTCOMES["valid"][1], label="Valid")
    ax.barh(rows, -table.invalid, height=BAR, color=OUTCOMES["invalid"][1], label="Invalid")
    ax.barh(rows, -table.placeholder, left=-table.invalid, height=BAR, color=OUTCOMES["placeholder"][1],
            label="Placeholder")  # fmt: skip
    for y, value in enumerate(table.valid):
        ax.text(value + 2, y, f"{value:.0f}%", va="center", fontsize=VALUE_SIZE, color=OUTCOMES["valid"][1],
                fontweight="bold" if table.index[y] == highlight else None)  # fmt: skip
    # "placeholder% / invalid%" at the outer end, each number in its segment's color, chained right to left.
    for y, (key, row) in enumerate(table.iterrows()):
        text = {"va": "center", "ha": "right", "fontsize": VALUE_SIZE, "fontweight": "bold" if key == highlight else None}
        piece = ax.text(-row.placeholder - row.invalid - 2, y, f"{row.invalid:.0f}%", color=OUTCOMES["invalid"][1],
                        **text)  # fmt: skip
        for part, color in ((" / ", "0.35"), (f"{row.placeholder:.0f}%", "0.5")):
            piece = ax.annotate(part, (0, 0.5), xycoords=piece, color=color, **text)
    _rows(ax, table.index, highlight)
    ax.set_xticks([-100, -50, 50, 100], ["100", "50", "50", "100"])  # zero is the joining edge itself
    ax.set_xlim(-190, 118)
    ax.spines["bottom"].set_bounds(-100, 118)  # the room left of -100 holds the numbers, not the scale
    # Two half-plots joined at zero: the zero line is their shared edge and runs down past the ticks to the
    # labels, each half labeled from the edge outwards.
    below = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([0, 0], [1, -0.3], transform=below, color="black", linewidth=0.6, clip_on=False)
    for x, ha, text in ((-6, "right", "Placeholder/Invalid PII (%)"), (6, "left", "Valid PII (%)")):
        ax.text(x, -0.2, text, transform=below, ha=ha, va="top", fontsize=LABEL_SIZE)


def _top(ax, share, highlight):
    """The share each rewriter's ten commonest values take, on a log axis; the original values hatched."""
    rows = range(len(share))
    ax.barh(rows, share, height=BAR, color=[SHAPE_COLORS[s] for s in share.index],
            hatch=["///" if s == GOLD else None for s in share.index], edgecolor="white", linewidth=0.4)  # fmt: skip
    for y, value in enumerate(share):
        ax.text(value * 1.15, y, f"{value:.2g}%", va="center", fontsize=VALUE_SIZE,
                fontweight="bold" if share.index[y] == highlight else None)  # fmt: skip
    _rows(ax, share.index, highlight)
    ax.set(xscale="log", xlim=(0.02, 250))
    ax.set_xlabel(f"Share of the top {TOP} values (%) $\\downarrow$", fontsize=LABEL_SIZE)  # lower is better
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()


def _rows(ax, keys, highlight):
    """The rule above the last row, the rewriters' names (``highlight``'s bold), no y ticks or spine."""
    ax.axhline(0.5, color="gray", linewidth=0.5, linestyle=(0, (2, 2)))
    ax.set_yticks(range(len(keys)), [NAMES[key] for key in keys])
    for text, key in zip(ax.get_yticklabels(), keys):
        if key == highlight:
            text.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


KINDS = {"cost_frontier": Kind(cost_points, cost_frontier, "Score")}


def plot(data, *, kind, style=None, ax=None, **options):
    """``replacement_shape``, a figure of two panels, or one panel of ``KINDS`` (``paper.plot_kind``)."""
    if kind == "replacement_shape":
        return replacement_shape(data, style=style or PaperStyle(width_pt=480, height_in=2.065), **options)
    return plot_kind(KINDS, data, kind=kind, style=style, ax=ax, **options)
