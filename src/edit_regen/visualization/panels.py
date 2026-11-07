"""The panels a reader's frame is drawn as, and the legends they share.

``relation`` is the paper's figure: PII detection rate (x) against a gain over
the unscrubbed models (y), 1.0 drawn dashed as the level of no scrubbing. A
visual has a treatment layer and may have a reference layer read against it.
With ``color_by: series`` the PII types are the colours and the reference sits
behind in open grey; with ``color_by: layer`` the two layers are the colours and
the PII types are told apart by marker shape. ``attack`` draws an attack score
itself on a log-FNR axis labelled as the detection rate, one marker per
scrubber. ``agreement`` draws one target model's gain against another's around
the diagonal. ``bars`` draws a gain over every PII type per strategy and layer,
and ``tex_table`` writes the same values as a table. The per-method panel is
``exposure.draw``.

Every drawer takes ``(ax, frame, style, *, ylabel, ...)`` and returns its legend
entries, text -> artist.
"""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator, NullFormatter

from .data import BASELINE_STRATEGY, REFERENCE, TREATMENT, DataError
from .style import BASELINE_LINE, COLORS, INK, LAYER_COLORS, MARKERS, REFERENCE_COLOR, label, pii_order

# Error bars are this many SDs over resampling draws unless a recipe says otherwise; not a confidence interval.
ERROR_SCALE = 1.96
# The 1-1.5-2-3-5-7 levels of a decade: a ratio axis spans less than one, where
# matplotlib's decade ticks name none of the levels a reader reads a ratio off.
LOG_LEVELS = (1, 1.5, 2, 3, 5, 7)
# One shape per scrubber of an attack panel, in the order named; the unscrubbed arm is the star.
STRATEGY_MARKERS = (*MARKERS, "P", "h", "p", "X")
# Detection rates labelled on the log-FNR axis: even steps of FNR, read as detection.
DETECTION_TICKS = (0, 50, 80, 90, 95, 98, 99)
# A legend handle whose text is a heading over the entries below it, set in bold.
HEADING = "heading"


def relation(ax, points, style, *, ylabel, error_scale=ERROR_SCALE):
    """Draw ``points``, one row per layer, strategy and PII type with ``detection_pct`` and ``gain``.

    A row missing either coordinate is not drawn. With ``gain_sd`` the
    treatment carries bars of ``error_scale`` SDs (both layers with
    ``color_by: layer``).
    """
    shown = points.dropna(subset=["detection_pct", "gain"])
    if not shown.layer.eq(TREATMENT).any():
        raise DataError("No drawable point: every selected cell lacks a gain or a detection rate")
    piis = pii_order(shown.pii_type)
    by_layer = style.color_by == "layer"
    bars = error_scale * shown.gain_sd.fillna(0) if "gain_sd" in shown else None
    if bars is not None and not by_layer:
        # Bars where they are drawn: the grey reference carries none.
        bars = bars.where(shown.layer.eq(TREATMENT), 0)
    ax.axhline(1.0, zorder=0, **BASELINE_LINE)
    entries, title = {}, None
    if by_layer:
        colors = {layer: style.colors.get(layer, LAYER_COLORS[layer]) for layer in (TREATMENT, REFERENCE)}
        for i, pii in enumerate(piis):
            for layer, color in colors.items():
                _marks(ax, shown[shown.pii_type.eq(pii) & shown.layer.eq(layer)], bars, MARKERS[i], color, style)
        for layer, color in colors.items():
            if shown.layer.eq(layer).any():
                entries[label(layer, style)] = Patch(color=color)
        for i, pii in enumerate(piis):
            entries[label(pii, style)] = Line2D(
                [], [], linestyle="none", marker=MARKERS[i], color=INK, markersize=style.marker_size
            )
    else:
        back = shown[shown.layer.eq(REFERENCE)]
        for i, pii in enumerate(piis):
            marks = back[back.pii_type.eq(pii)]
            # Open and a size larger, behind: a treatment that moved nothing sits inside its own reference ring.
            ax.plot(marks.detection_pct, marks.gain, MARKERS[i], linestyle="none", markersize=style.marker_size + 1.5,
                    markerfacecolor="none", markeredgecolor=REFERENCE_COLOR, markeredgewidth=0.9, zorder=1)  # fmt: skip
            front = shown[shown.pii_type.eq(pii) & shown.layer.eq(TREATMENT)]
            if not front.empty:
                entries[label(pii, style)] = _marks(ax, front, bars, MARKERS[i], style.colors.get(pii, COLORS[i]), style)
        if back.empty:
            title = "PII Type:"
        else:
            entries[label(REFERENCE, style)] = Line2D(
                [], [], linestyle="none", marker="o", markerfacecolor="none", markeredgecolor=REFERENCE_COLOR,
                markeredgewidth=0.9, markersize=style.marker_size + 1.5,
            )  # fmt: skip
    # Last, after the series: the level they are read against.
    entries[label(BASELINE_STRATEGY, style)] = Line2D([], [], **BASELINE_LINE)
    ax.set(xlabel="PII Detection Rate (%)", ylabel=ylabel, xlim=_detection_limits(shown.detection_pct))
    ax.grid()
    reach = 0 if bars is None else bars
    low, high = _gain_limits(shown.gain - reach, shown.gain + reach, log=style.yscale == "log")
    log_yaxis(ax, low, high) if style.yscale == "log" else ax.set_ylim(low, high)
    if style.legend:
        legend(ax, entries, style, title)
    return entries


def agreement(ax, points, style, *, ylabel, error_scale=ERROR_SCALE):
    """The treatment layer's gain (x) against the reference layer's (y), each run's own target model.

    One point per strategy and PII type measured in both, coloured and shaped by
    PII type, around y = x; Pearson's and Spearman's correlation over the points
    sit in the lower right. Bars are ``error_scale`` SDs on both axes.
    """
    gains = points.set_index(["strategy", "pii_type", "layer"])[["gain", "gain_sd"]].unstack("layer")
    if REFERENCE not in gains.columns.get_level_values("layer"):
        raise ValueError("an agreement panel reads its y from reference_csv, and none is named")
    paired = gains.dropna(subset=[("gain", TREATMENT), ("gain", REFERENCE)]).reset_index()
    if len(paired) < 3:
        raise DataError(f"An agreement panel needs 3 cells measured in both runs; {len(paired)} are")
    x, y = paired[("gain", TREATMENT)], paired[("gain", REFERENCE)]
    xerr, yerr = (error_scale * paired[("gain_sd", layer)].fillna(0) for layer in (TREATMENT, REFERENCE))
    low, high = _gain_limits(pd.concat([x - xerr, y - yerr]), pd.concat([x + xerr, y + yerr]), log=False)
    ax.plot([low, high], [low, high], zorder=1, **BASELINE_LINE)
    # Named just under the line near its top end, along it: the axes are equal, so it climbs at 45 degrees.
    near_top = low + 0.92 * (high - low)
    ax.annotate("$y = x$", (near_top, near_top), xytext=(2, -2), textcoords="offset points", ha="center",
                va="top", rotation=45, rotation_mode="anchor", color="0.35", fontsize=style.font_size - 2)  # fmt: skip
    entries = {}
    for i, pii in enumerate(pii_order(paired.pii_type)):
        cell = paired.pii_type.eq(pii)
        entries[label(pii, style)] = ax.errorbar(
            x[cell], y[cell], xerr=xerr[cell], yerr=yerr[cell], fmt=MARKERS[i], linestyle="none", capsize=2,
            markersize=style.marker_size, color=style.colors.get(pii, COLORS[i]), zorder=3,
        )  # fmt: skip
    # Spearman's is Pearson's over the ranks, ties averaged.
    pearson, spearman = x.corr(y), x.rank().corr(y.rank())
    ax.annotate(f"Pearson $r$ = {pearson:.2f}\nSpearman $\\rho$ = {spearman:.2f}\n$n$ = {len(paired)}",
                (1, 0), xycoords="axes fraction", xytext=(-4, 4), textcoords="offset points", ha="right",
                va="bottom", fontsize=style.font_size - 2, linespacing=1.3)  # fmt: skip
    ax.set(xlim=(low, high), ylim=(low, high), aspect="equal", xlabel=f"{ylabel}, {label(TREATMENT, style)}",
           ylabel=f"{ylabel}, {label(REFERENCE, style)}")  # fmt: skip
    ax.grid()
    if style.legend:
        legend(ax, entries, style, "PII Type:")
    return entries


def attack(ax, scores, style, *, ylabel, error_scale=ERROR_SCALE):
    """Draw the detection rate against the attack score, colour per PII type and shape per scrubber.

    ``scores`` has one row per strategy and PII type with ``detection_pct``,
    ``score`` and ``score_sd``; the unscrubbed arm is a filled star at no
    detection. The axis is the FNR on a log scale, reversed and labelled as the
    detection rate, so the scrubbers crowded at 95-99% are told apart. A row
    without a detection rate is not drawn.
    """
    shown = scores.dropna(subset=["detection_pct", "score"])
    strategies = [s for s in dict.fromkeys(shown.strategy) if s != BASELINE_STRATEGY]
    if not strategies:
        raise DataError("No drawable point: every selected scrubber lacks a score or a detection rate")
    if len(strategies) > len(STRATEGY_MARKERS):
        raise DataError(f"An attack panel tells at most {len(STRATEGY_MARKERS)} scrubbers apart by shape")
    shapes = {**dict(zip(strategies, STRATEGY_MARKERS)), BASELINE_STRATEGY: "*"}
    entries = {}
    for i, pii in enumerate(pii_order(shown.pii_type)):
        color = style.colors.get(pii, COLORS[i])
        entries[label(pii, style)] = Line2D([], [], linestyle="none", marker="s", color=color,
                                            markersize=style.marker_size)  # fmt: skip
        for name, shape in shapes.items():
            row = shown[shown.pii_type.eq(pii) & shown.strategy.eq(name)]
            if row.empty:
                continue
            base = name == BASELINE_STRATEGY
            # Open shapes, so that neighbours overlap legibly; lines are drawn as they are.
            filled = base or shape in ("x", "+")
            ax.errorbar(
                100 - row.detection_pct, row.score, yerr=error_scale * row.score_sd.fillna(0), fmt=shape,
                linestyle="none", capsize=0, markersize=style.marker_size * (1.8 if base else 1), color=color,
                markerfacecolor=color if filled else "none", zorder=4 if base else 3,
            )  # fmt: skip
    for name, shape in shapes.items():
        base = name == BASELINE_STRATEGY
        entries[label(name, style) + (" (all PII)" if base else "")] = Line2D(
            [], [], linestyle="none", marker=shape, color=INK, markerfacecolor=INK if base or shape in ("x", "+")
            else "none", markersize=style.marker_size * (1.8 if base else 1),
        )  # fmt: skip
    reach = error_scale * shown.score_sd.fillna(0)
    low, high = float((shown.score - reach).min()), float((shown.score + reach).max())
    padding = max(1.0, 0.06 * (high - low))
    fnr = 100 - shown.detection_pct
    ax.set_xscale("log")
    ax.set(xlabel="PII Detection Rate (%)", ylabel=ylabel, xlim=(fnr.max() * 1.18, fnr.min() / 1.18),
           ylim=(max(0.0, low - padding), high + padding))  # fmt: skip
    ax.xaxis.set_major_locator(FixedLocator([100 - tick for tick in DETECTION_TICKS]))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{tick:g}" for tick in DETECTION_TICKS]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid()
    if style.legend:
        legend(ax, entries, style)
    return entries


def bar_rows(totals, style, *, error_scale=ERROR_SCALE):
    """The bars ``totals`` draws: one row per pair and layer with its pair's name, its layer's name and the value.

    ``totals`` has one row per layer and strategy with ``gain`` (and ``gain_sd``
    when it has a spread over draws); the two layers pair by their order, and a
    pair is named by its treatment. The reference comes first: it is the arm
    the treatment is read against. ``spread`` is ``error_scale`` SDs, or N/A.
    """
    treatment = totals[totals.layer.eq(TREATMENT)].reset_index(drop=True)
    reference = totals[totals.layer.eq(REFERENCE)].reset_index(drop=True)
    if not reference.empty and len(reference) != len(treatment):
        raise DataError("Bars pair the reference strategies with the treatment's, so their counts must match")
    pairs = [label(name, style) for name in treatment.strategy]
    return pd.concat(
        [
            pd.DataFrame({
                "pair": pairs, "layer": layer, "column": label(layer, style), "gain": rows.gain.to_numpy(),
                "spread": error_scale * rows.gain_sd.to_numpy() if "gain_sd" in rows and error_scale else np.nan,
            })  # fmt: skip
            for layer, rows in ((REFERENCE, reference), (TREATMENT, treatment))
            if not rows.empty
        ],
        ignore_index=True,
    )


def bars(ax, totals, style, *, ylabel, error_scale=ERROR_SCALE):
    """Draw the bars of ``bar_rows`` side by side per pair."""
    rows = bar_rows(totals, style, error_scale=error_scale)
    pairs = list(dict.fromkeys(rows.pair))
    columns = list(dict.fromkeys(rows.layer))
    width = 0.8 / len(columns)
    x = np.arange(len(pairs))
    entries = {}
    for i, layer in enumerate(columns):
        bar = rows[rows.layer.eq(layer)]
        spread = None if bar.spread.isna().all() else bar.spread
        entries[bar.column.iloc[0]] = ax.bar(
            x + (i - (len(columns) - 1) / 2) * width, bar.gain, width, yerr=spread,
            color=style.colors.get(layer, LAYER_COLORS[layer]), capsize=2, error_kw={"linewidth": 0.8}, zorder=2,
        )  # fmt: skip
    ax.axhline(1.0, zorder=3, **BASELINE_LINE)
    entries[label(BASELINE_STRATEGY, style)] = Line2D([], [], **BASELINE_LINE)
    # A long name breaks onto a second line rather than into its neighbour's.
    ax.set_xticks(x, [textwrap.fill(pair, 10) if len(pair) > 13 else pair for pair in pairs])
    ax.set(ylabel=ylabel, ylim=(0, None))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    if style.legend == "inside":
        ax.legend(list(entries.values()), list(entries), loc="upper right", frameon=False,
                  ncol=style.legend_columns or 1)  # fmt: skip
    elif style.legend:
        figure_legend(ax.figure, entries, columns=style.legend_columns)
    return entries


# A gain moving less than this against its reference is drawn level.
LEVEL = 0.06
# Up and down are a vertical arrow tilted 25 degrees to the right, steeper than 45 and narrower.
ARROWS = {
    "up": r"\textcolor{red!80!black}{\rotatebox[origin=c]{-25}{$\uparrow$}}",
    "down": r"\textcolor{green!50!black}{\rotatebox[origin=c]{25}{$\downarrow$}}",
    "level": r"\textcolor{gray}{$\rightarrow$}",
}


def tex_table(panels, *, label):
    """A booktabs wrap table (``wrapfig``) of bar panels: a row per pair, a column group per panel, a column per layer.

    ``panels`` is (title, rows) per panel, rows as ``bar_rows`` gives them; the
    spread is not printed. Every column after a group's first (the reference)
    carries an arrow against the reference: grey and level within ``LEVEL``,
    red up or green down otherwise. The caption is left to the paper; the
    preamble needs ``wrapfig``, ``booktabs``, ``graphicx`` and ``xcolor``.
    """
    groups = [(title, list(dict.fromkeys(rows.column))) for title, rows in panels]
    pairs = list(dict.fromkeys(panels[0][1].pair))
    header = " & ".join(rf"\multicolumn{{{len(columns)}}}{{c}}{{{title}}}" for title, columns in groups)
    rules, start = [], 2
    for _, columns in groups:
        rules.append(rf"\cmidrule(lr){{{start}-{start + len(columns) - 1}}}")
        start += len(columns)
    lines = [
        r"\begin{wraptable}{r}{0.5\textwidth}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{}",
        rf"\label{{tab:{label}}}",
        # Scaled to the wrap width: the header and scrubber names run slightly past half a text width.
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "".join("c" * len(columns) for _, columns in groups) + "}",
        r"\toprule",
        rf" & {header} \\",
        "".join(rules),
        "Scrubber & " + " & ".join(column for _, columns in groups for column in columns) + r" \\",
        r"\midrule",
    ]
    for pair in pairs:
        cells = []
        for (_, rows), (_, columns) in zip(panels, groups):
            reference = None
            for column in columns:
                (row,) = rows[rows.pair.eq(pair) & rows.column.eq(column)].itertuples()
                arrow = "" if reference is None else rf"\,{_arrow(reference, row)}"
                cells.append(f"${row.gain:.2f}${arrow}")
                reference = reference or row
        lines.append(f"{pair} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{wraptable}", ""]
    return "\n".join(lines)


def _arrow(reference, row):
    """The direction of ``row`` against ``reference``: level within ``LEVEL``, tilted otherwise."""
    gap = row.gain - reference.gain
    return ARROWS["level" if abs(gap) <= LEVEL else "up" if gap > 0 else "down"]


def legend(ax, entries, style, title=None):
    """Inside the panel's empty upper-left corner, in a column right of the figure, or above it.

    An entry whose handle is a ``heading`` is set in bold.
    """
    handles, texts = list(entries.values()), list(entries)
    if style.legend == "right":
        drawn = ax.figure.legend(
            handles, texts, loc="outside right center", ncol=style.legend_columns or 1, title=title,
            frameon=False, handletextpad=0.3, labelspacing=0.35, borderaxespad=1.0, borderpad=0.1
        )  # fmt: skip
    elif style.legend == "inside":
        drawn = ax.legend(
            handles, texts, loc="upper left", ncol=style.legend_columns or 1, title=title, frameon=False,
            alignment="left", borderpad=0.1, labelspacing=0.25, handletextpad=0.4,
        )  # fmt: skip
    else:
        drawn = figure_legend(ax.figure, entries, columns=style.legend_columns, title=title)
    if title:
        drawn.get_title().set_fontsize(style.font_size - 1)
    for handle, text in zip(handles, drawn.get_texts()):
        if isinstance(handle, Line2D) and handle.get_gid() == HEADING:
            text.set_fontweight("bold")
    return drawn


def heading():
    """A handle that draws nothing, for an entry that heads the ones below it."""
    return Line2D([], [], linestyle="none", gid=HEADING)


def figure_legend(fig, entries, *, columns=None, **kwargs):
    """A legend above the figure in the widest layout, up to ``columns``, that fits its width.

    An overflowing figure legend is drawn past the frame rather than clipped, so
    the layout is measured rather than trusted.
    """
    handles, texts = list(entries.values()), list(entries)
    for count in range(min(columns or len(texts), len(texts)), 0, -1):
        drawn = fig.legend(handles, texts, loc="outside upper center", ncol=count, frameon=False, **kwargs)
        fig.canvas.draw()
        if count == 1 or drawn.get_window_extent().width <= fig.get_window_extent().width:
            return drawn
        drawn.remove()


def log_yaxis(ax, low, high):
    """Log y-axis over the limits, labelled at every log level inside them."""
    if low <= 0:
        raise ValueError("A log axis needs a positive lower limit")
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    levels = sorted(level * 10.0**power for power in range(-3, 4) for level in LOG_LEVELS)
    ticks = [level for level in levels if low <= level <= high]
    if len(ticks) < 2:
        # A span narrower than two levels is labelled at plain steps instead.
        ticks = [tick for tick in MaxNLocator(4).tick_values(low, high) if low <= tick <= high]
    if len(ticks) >= 2:
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([f"{tick:g}" for tick in ticks]))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _marks(ax, selected, bars, marker, color, style):
    if selected.empty:
        return None
    if bars is None:
        (artist,) = ax.plot(selected.detection_pct, selected.gain, marker, linestyle="none",
                            markersize=style.marker_size, color=color, zorder=3)  # fmt: skip
        return artist
    return ax.errorbar(
        selected.detection_pct, selected.gain, yerr=bars[selected.index], fmt=marker, linestyle="none",
        capsize=2, markersize=style.marker_size, color=color, zorder=3,
    )  # fmt: skip


def _detection_limits(rates):
    """Span the drawn rates with a margin: the stretch below the weakest scrubber is not reserved."""
    low, high = float(rates.min()), float(rates.max())
    padding = max(1.0, 0.06 * (high - low))
    return low - padding, high + padding


def _gain_limits(lower, upper, *, log):
    """Limits holding every point and whisker and the 1.0 level; a ratio's margin is a factor."""
    low, high = float(min(1.0, lower.min())), float(max(1.0, upper.max()))
    if log:
        # A whisker that reaches 0 has no place on a log axis: the frame stops
        # at the lowest positive level it must show.
        reached = pd.concat([lower, pd.Series([1.0])])
        low = float(reached[reached > 0].min())
        margin = max(1.05, (high / low) ** 0.08)
        return low / margin, high * margin
    padding = max(0.05, 0.08 * (high - low))
    return max(0.0, low - padding), high + padding
