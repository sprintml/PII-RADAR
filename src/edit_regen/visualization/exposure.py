"""The per-method panel: one point per method, its detection rate against its exposure or its gain.

**Exposure** is the share of *all* PII the attack reaches in the released model:
per PII type the FNR times the scrubbed half of the attack panel, averaged over
the types as the detection rate on x is. It rewards detection by construction,
which is the point: it is what reaches an attacker. ``kind: method_gain`` draws
each method's gain over every PII type on y instead, on a linear axis.
"""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
from matplotlib.transforms import ScaledTranslation

from .data import BASELINE_STRATEGY, MASKED_SUFFIX, TREATMENT, DataError
from .panels import heading, legend
from .style import BASELINE_LINE, COLORS, REFERENCE_COLOR, label

# The methods that mask what they detect; every other one rewrites it. A masked twin masks too.
MASKING = ("openpipe", "piiranha", "presidio", "privacy_filter")
# The headings the legend lists the methods under.
METHOD_KINDS = ("Masking", "Rewriting")
# A colour per method, a tool's masking and rewriting alike; `style.colors` overrides it,
# a method in neither is grey. Drawn at ALPHA, so the solid star stays in front.
METHOD_COLORS = {
    "regen_lora_2x_masked": "#F28E9E", "regen_new_better_masked": "#F28E9E", "privacy_filter": "#009E73",
    "openpipe": "#0072B2", "openpipe_regen": "#0072B2",
    "piiranha": "#8E6BBE", "presidio": "#7F7F7F", "anonymizer_4b": "#8C564B", "privasis": "#F2C12E",
    "privasis_cleaner_4b": "#B07D00",
}  # fmt: skip
ALPHA = 0.75
# The exposure y: linear to 1%, log above, the linear stretch as tall as matplotlib's symlog
# with linscale 0.7. The methods take the axis to TOP at least; the unscrubbed level sits
# GAP decades above that, past a break, and the axis ends HEADROOM above it.
LINEAR = 0.7 / 0.9
TICKS = (0, 0.5, 1, 2, 5, 10)
TOP = 11
GAP, HEADROOM = 0.3, 0.2
# A gain panel's y starts at most here, below the unscrubbed 1.0 and the name under its line.
GAIN_FLOOR = 0.75


def exposures(scores):
    """One row per method: its detection rate and its exposure, both averaged over the PII types.

    ``scores`` is the scrubbed half of an attack panel, one row per strategy and
    PII type. A type's exposure is the share of all its values that survive
    scrubbing and are then hit by the attack, the FNR times the survivors' hit
    rate, in percent. The unscrubbed arm keeps its row at no detection: its
    exposure is its attack on all of its PII, the level every method starts from.
    """
    frame = scores.dropna(subset=["detection_pct", "score"])
    frame = frame.assign(exposure_pct=(100 - frame.detection_pct) / 100 * frame.score)
    return (
        frame.groupby(["corpus", "strategy"], sort=False)
        .agg(detection_pct=("detection_pct", "mean"), exposure_pct=("exposure_pct", "mean"),
             pii_types=("pii_type", "nunique"))
        .reset_index()
        .assign(layer=TREATMENT)
    )  # fmt: skip


def draw(ax, points, style, *, ylabel, highlight, value="exposure_pct", names="all", places=None,
         detection_from=70, frontier_without=None, arrow_from=None, arrow_label_at=0.5):  # fmt: skip
    """Draw each method's detection rate against ``value``, ``highlight`` a red star named in red.

    ``value`` is ``exposure_pct``, or ``gain`` on a linear axis from below the
    unscrubbed 1.0, whose name then sits under its line at the left. The others
    are filled circles (masking) or diamonds (rewriting) in their
    ``METHOD_COLORS``. A method is named in its colour beside its point when
    ``names`` is "all" or lists it, and in the legend otherwise, under its kind;
    "highlight" names only the star. ``places`` sets a name's offset from its
    point in points, ``[dx, dy, align]``, with a fourth item ``leader`` for a
    line to it; a method not placed is named on its left. The exposure axis is
    linear to 1% and log above, so the methods near zero read as near zero and
    the rest keep apart; the unscrubbed level is the dashed "No scrubbing" line,
    past a break in the axis so that its height does not press the methods
    together. With ``frontier_without`` the prior methods (all but the highlight
    and those listed) get their Pareto frontier, the region it dominates shaded.
    With ``arrow_from`` an arrow runs from that method to the star, labelled with
    how many times lower the star's value is, ``arrow_label_at`` of the way up it.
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
            ax.plot(row.detection_pct, row[value], "*", markersize=2.3 * style.marker_size, color=color,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=5)  # fmt: skip
        else:
            ax.plot(row.detection_pct, row[value], **_marker(row.strategy, color, style))
        if ours or row.strategy in named:
            dx, dy, align, *leader = places.get(row.strategy, (-8, 0, "right"))
            line = {"arrowprops": dict(arrowstyle="-", color="0.7", lw=0.5, shrinkA=1, shrinkB=4)} if leader else {}
            ax.annotate(
                label(row.strategy, style), (row.detection_pct, row[value]), xytext=(dx, dy),
                textcoords="offset points", ha=align, va="center", color=color, fontweight="bold",
                fontsize=style.font_size + (2.5 if ours else -2.5), **line,
            )  # fmt: skip
    level = float(base.iloc[0]) if not base.empty else None
    ax.set(xlabel="PII Detection Rate (%)", ylabel=ylabel, xlim=(detection_from, 100.5))
    gain = value == "gain"
    top = _gain_yaxis(ax, points.gain) if gain else _exposure_yaxis(ax, points.exposure_pct, level)
    if arrow_from is not None:
        _ratio_arrow(ax, points.set_index("strategy"), arrow_from, highlight, value, style, arrow_label_at)
    if frontier_without is not None:
        prior = points[~points.strategy.isin([highlight, *frontier_without])]
        _frontier(ax, prior, value, level if level is not None else top, detection_from, style)
    if level is not None:
        ax.axhline(level, zorder=1, **BASELINE_LINE)
        # A gain's star sits just above the line at the right, so there the name goes under it at the left.
        ax.annotate(label(BASELINE_STRATEGY, style), (0 if gain else 1, level), xycoords=("axes fraction", "data"),
                    xytext=(2, -1.5) if gain else (-2, 1.5), textcoords="offset points",
                    ha="left" if gain else "right", va="top" if gain else "bottom", color="0.35",
                    fontsize=style.font_size - 2.5)  # fmt: skip
    ax.grid()
    # The methods named beside no point, each kind under its heading, by name.
    entries, blank = {}, heading()
    unnamed = {label(name, style): name for name in points.strategy if name != highlight and name not in named}
    for kind, masks in zip(METHOD_KINDS, (True, False)):
        methods = {text: name for text, name in sorted(unnamed.items(), key=lambda item: item[0].casefold())
                   if _masks(name) == masks}  # fmt: skip
        if methods:
            if entries:  # two blank rows between the kinds
                entries[" "] = blank
                entries["  "] = blank
            entries[kind] = blank
            entries.update({text: Line2D([], [], **_marker(name, colors.get(name, REFERENCE_COLOR), style))
                            for text, name in methods.items()})  # fmt: skip
    if style.legend and entries:
        legend(ax, entries, style)
    return entries


def _exposure_yaxis(ax, values, level):
    """Linear to 1%, log above, to TOP at least; an unscrubbed ``level`` above that sits past a break.

    Returns the top of the methods' stretch.
    """
    top = max(TOP, 1.4 * float(values.max()))
    if level is None or level <= top:
        ax.set_yscale("function", functions=(_scale, _unscale))
        ax.set_ylim(0, top if level is None else max(top, 1.2 * level))
    else:
        forward, inverse = _broken_scale(top, level)
        ax.set_yscale("function", functions=(forward, inverse))
        ax.set_ylim(0, float(inverse(forward(level) + HEADROOM)))
        _axis_break(ax, inverse, _scale(top))
    ticks = [tick for tick in TICKS if tick <= top] + ([level] if level is not None else [])
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{tick:g}" if tick != level else f"{tick:.0f}" for tick in ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    return top


def _gain_yaxis(ax, values):
    """Linear, from below the unscrubbed 1.0 (GAIN_FLOOR at most) to just above the highest gain; returns the top."""
    top = 1.08 * float(values.max())
    ax.set_ylim(min(GAIN_FLOOR, 0.95 * float(values.min())), top)
    return top


def _frontier(ax, prior, value, top, left, style):
    """The staircase no prior method gets past on both axes, from the left edge up to ``top``, shaded above."""
    front, best = [], np.inf
    for _, row in prior.sort_values("detection_pct", ascending=False).iterrows():
        if row[value] < best:
            best = row[value]
            front.append((row.detection_pct, row[value]))
    front.sort()
    xs, ys = [left], [front[0][1]]
    for i, (x, _) in enumerate(front):
        xs += [x, x]
        ys += [front[i][1], front[i + 1][1] if i + 1 < len(front) else top]
    ax.plot(xs, ys, color="0.45", linewidth=1.0, linestyle=(0, (3, 2)), zorder=2)
    ax.fill_between(xs, ys, top, color="0.88", linewidth=0, zorder=0)
    ax.annotate("Prior-work frontier", (left, front[0][1]), xytext=(3, -2), textcoords="offset points", ha="left",
                va="top", color="0.4", fontsize=style.font_size - 2.5, style="italic")  # fmt: skip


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


def _marker(strategy, color, style):
    return dict(linestyle="none", marker="o" if _masks(strategy) else "D", markersize=1.1 * style.marker_size,
                markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.6, alpha=ALPHA, zorder=3)


def _masks(strategy):
    return strategy in MASKING or strategy.endswith(MASKED_SUFFIX)


def _scale(values):
    """Linear to 1, log above, in decades."""
    values = np.asarray(values, dtype=float)
    return np.where(values <= 1, LINEAR * values, LINEAR + np.log10(np.maximum(values, 1)))


def _unscale(scaled):
    scaled = np.asarray(scaled, dtype=float)
    return np.where(scaled <= LINEAR, scaled / LINEAR, 10 ** (np.maximum(scaled, LINEAR) - LINEAR))


def _broken_scale(top, level):
    """The exposure scale to ``top``, then ``top`` to ``level`` squeezed into the gap, and on at that rate."""
    start = float(_scale(top))
    rate = GAP / (float(_scale(level)) - start)

    def forward(values):
        scaled = _scale(values)
        return np.where(scaled <= start, scaled, start + (scaled - start) * rate)

    def inverse(scaled):
        scaled = np.asarray(scaled, dtype=float)
        return _unscale(np.where(scaled <= start, scaled, start + (scaled - start) / rate))

    return forward, inverse


def _axis_break(ax, inverse, start):
    """Two slashes across the y axis in the gap above ``start``, with the axis line cut between them."""
    low, high = start + 0.25 * GAP, start + 0.75 * GAP
    spine = ax.get_yaxis_transform()
    # The cut ends half a line width inside the axes, just past the spine, so nothing drawn in the panel is cut.
    inside = ScaledTranslation(ax.spines["left"].get_linewidth() / 144, 0, ax.figure.dpi_scale_trans)
    ax.add_patch(Rectangle((-0.02, float(inverse(low))), 0.02, float(inverse(high) - inverse(low)),
                           transform=spine + inside, facecolor=ax.get_facecolor(), edgecolor="none", clip_on=False,
                           zorder=3))  # fmt: skip
    for edge in (low, high):
        ax.plot([-0.018, 0.018], [float(inverse(edge - 0.04)), float(inverse(edge + 0.04))], transform=spine,
                color="black", linewidth=0.6, clip_on=False, zorder=4)  # fmt: skip
