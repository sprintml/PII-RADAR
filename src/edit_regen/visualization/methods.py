"""The per-method panel: one point per method, its detection rate against its gain or its attack score.

A method's detection rate and value are each averaged over the PII types.
``kind: method_gain`` draws its gain over every PII type, on a linear axis from
below the unscrubbed 1.0; ``kind: method_score`` draws its scrubbed models'
attack on the PII they missed, against the unscrubbed models' attack on all of
theirs. ``highlight`` is a red star named in red; the others are filled circles
(masking) or diamonds (rewriting) in their ``METHOD_COLORS``, named in the legend
under their kind (``method_legend``, which the cost frontier shares).
"""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from .data import BASELINE_STRATEGY, MASKED_SUFFIX, DataError
from .panels import heading, legend
from .style import BASELINE_LINE, COLORS, REFERENCE_COLOR, label

# The methods that mask what they detect; every other one rewrites it. A masked twin masks too.
MASKING = ("openpipe", "piiranha", "presidio", "privacy_filter")
# The headings the legend lists the methods under.
METHOD_KINDS = ("Masking", "Rewriting")
# A color per method, a tool's masking and rewriting alike; `style.colors` overrides it,
# a method in neither is gray. Drawn at ALPHA, so the solid star stays in front.
METHOD_COLORS = {
    "regen_new_better_masked": "#F28E9E", "privacy_filter": "#009E73",
    "openpipe": "#0072B2", "openpipe_regen": "#0072B2",
    "piiranha": "#8E6BBE", "presidio": "#7F7F7F", "anonymizer_4b": "#8C564B", "privasis": "#F2C12E",
    "privasis_cleaner_4b": "#B07D00",
}  # fmt: skip
ALPHA = 0.75
# x starts here: every method detects more.
DETECTION_FROM = 70
# A gain panel's y starts at most here, below the unscrubbed 1.0 and the name under its line.
GAIN_FLOOR = 0.75
# A score panel's y starts this many points below the unscrubbed level.
SCORE_MARGIN = 3


def averages(scores):
    """One row per method: its detection rate and attack score, both averaged over the PII types.

    ``scores`` is the scrubbed half of an attack panel, one row per strategy and
    PII type. The unscrubbed arm keeps its row at no detection, its score its
    attack on all of its PII: the level every method is read against.
    """
    frame = scores.dropna(subset=["detection_pct", "score"])
    return (
        frame.groupby(["corpus", "strategy"], sort=False)
        .agg(detection_pct=("detection_pct", "mean"), score=("score", "mean"), pii_types=("pii_type", "nunique"))
        .reset_index()
    )  # fmt: skip


def with_gains(points, gains):
    """``points`` with each method's gain; the unscrubbed arm's is 1, the level drawn as a line."""
    frame = points.merge(gains, on="strategy", how="left")
    frame.loc[frame.strategy.eq(BASELINE_STRATEGY), "gain"] = 1.0
    return frame


def draw(ax, points, style, *, ylabel, highlight, value, names="all", places=None, arrow_from=None,
         arrow_label_at=0.5):  # fmt: skip
    """Draw each method's detection rate against ``value`` (``gain`` or ``score``), ``highlight`` a red star.

    A method is named in its color beside its point when ``names`` is "all" or
    lists it, and in the legend otherwise, under its kind; "highlight" names only
    the star. ``places`` sets a name's offset from its point in points,
    ``[dx, dy, align]``, with a fourth item ``leader`` for a line to it; a method
    not placed is named on its left. The unscrubbed level is the dashed "No
    scrubbing" line, named under it at the left. With ``arrow_from`` an arrow runs
    from that method to the star, labeled with how many times lower the star's
    value is, ``arrow_label_at`` of the way up it.
    """
    base = points[points.strategy.eq(BASELINE_STRATEGY)][value]
    points = points[points.strategy.ne(BASELINE_STRATEGY)]
    if highlight not in set(points.strategy):
        raise DataError(f"{highlight} is not among the drawn methods")
    if isinstance(names, str) and names not in ("all", "highlight"):
        raise ValueError('names must be "all", "highlight" or a list of methods')
    named = set(points.strategy) if names == "all" else set() if names == "highlight" else set(names)
    places = places or {}
    colors = {**METHOD_COLORS, **style.colors}
    for _, row in points.iterrows():
        ours = row.strategy == highlight
        color = COLORS[2] if ours else colors.get(row.strategy, REFERENCE_COLOR)
        if ours:
            star(ax, row.detection_pct, row[value], style)
        else:
            ax.plot(row.detection_pct, row[value], **marker(row.strategy, color, style))
        if ours or row.strategy in named:
            _name(ax, row, value, color, places.get(row.strategy, (-8, 0, "right")), style, ours=ours)
    level = float(base.iloc[0]) if not base.empty else None
    _value_axes(ax, points, value, level, ylabel, style)
    if arrow_from is not None:
        _ratio_arrow(ax, points.set_index("strategy"), arrow_from, highlight, value, style, arrow_label_at)
    if level is not None:
        ax.axhline(level, zorder=1, **BASELINE_LINE)
        # The star sits just above the line at the right, so the name goes under it at the left.
        ax.annotate(label(BASELINE_STRATEGY, style), (0, level), xycoords=("axes fraction", "data"), xytext=(2, -1.5),
                    textcoords="offset points", ha="left", va="top", color="0.35",
                    fontsize=style.font_size - 2.5)  # fmt: skip
    ax.grid()
    entries = method_legend([name for name in points.strategy if name != highlight and name not in named], style)
    if style.legend and entries:
        legend(ax, entries, style)
    return entries


def star(ax, x, y, style):
    """The highlighted method's point: a red star a size up, in front of every other."""
    ax.plot(x, y, "*", markersize=2.3 * style.marker_size, color=COLORS[2], markeredgecolor="white",
            markeredgewidth=0.5, zorder=5)  # fmt: skip


def _name(ax, row, value, color, place, style, *, ours):
    """A method's name beside its point, offset by ``place`` (``[dx, dy, align(, leader)]``), the star's larger."""
    dx, dy, align, *leader = place
    line = {"arrowprops": dict(arrowstyle="-", color="0.7", lw=0.5, shrinkA=1, shrinkB=4)} if leader else {}
    ax.annotate(
        label(row.strategy, style), (row.detection_pct, row[value]), xytext=(dx, dy),
        textcoords="offset points", ha=align, va="center", color=color, fontweight="bold",
        fontsize=style.font_size + (2.5 if ours else -2.5), **line,
    )  # fmt: skip


def _value_axes(ax, points, value, level, ylabel, style):
    """The detection axis from ``DETECTION_FROM``; a gain's axis down to ``GAIN_FLOOR``, a score's from below ``level``."""
    ax.set(xlabel="PII Detection Rate (%)", ylabel=ylabel, xlim=(DETECTION_FROM, 100.5))
    if value == "gain":
        ax.set_ylim(min(GAIN_FLOOR, 0.95 * float(points.gain.min())), 1.08 * float(points.gain.max()))
    else:
        ax.set_ylim(level - SCORE_MARGIN, 1.06 * max(float(points[value].max()), level))
        # A score's label is long: a touch smaller, in one line along the figure's height rather than the panel's.
        ax.set_ylabel(ylabel, va="bottom", fontsize=(style.label_size or style.font_size - 1) - 2)
        ax.yaxis.set_label_coords(-0.13, 0.5, transform=blended_transform_factory(ax.transAxes, ax.figure.transFigure))


def method_legend(methods, style):
    """The ``methods``' markers by name, each kind under its heading, two blank rows between the kinds."""
    colors = {**METHOD_COLORS, **style.colors}
    entries, blank = {}, heading()
    names = {label(name, style): name for name in methods}
    for kind, masks in zip(METHOD_KINDS, (True, False)):
        chosen = {text: name for text, name in sorted(names.items(), key=lambda item: item[0].casefold())
                  if masks_spans(name) == masks}  # fmt: skip
        if chosen:
            if entries:
                entries[" "] = blank
                entries["  "] = blank
            entries[kind] = blank
            entries.update({text: Line2D([], [], **marker(name, colors.get(name, REFERENCE_COLOR), style))
                            for text, name in chosen.items()})  # fmt: skip
    return entries


def marker(strategy, color, style):
    """A method's marker: a circle when it masks, a diamond when it rewrites."""
    return dict(linestyle="none", marker="o" if masks_spans(strategy) else "D", markersize=1.1 * style.marker_size,
                markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.6, alpha=ALPHA, zorder=3)


def masks_spans(strategy):
    return strategy in MASKING or strategy.endswith(MASKED_SUFFIX)


def _ratio_arrow(ax, points, source, target, value, style, at=0.5):
    """An arrow from ``source``'s point to ``target``'s, named by the ratio of ``value`` on its left,
    ``at`` of its way from ``target`` (0) to ``source`` (1) on the y scale."""
    (x0, y0), (x1, y1) = (points.loc[name, ["detection_pct", value]] for name in (source, target))
    ax.annotate("", (x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="0.3", lw=0.9, shrinkA=7,
                                                               shrinkB=10), zorder=4)  # fmt: skip
    scale = ax.yaxis.get_transform()
    low, high = scale.transform(np.array([y1, y0]))
    height = float(scale.inverted().transform(np.array([low + at * (high - low)]))[0])
    ax.annotate(f"{y0 / y1:.1f}$\\times$ lower leakage", (x1 + at * (x0 - x1), height), xytext=(-5, 0),
                textcoords="offset points", ha="right", va="center", color="0.25", fontsize=style.font_size - 1.5)
