"""The figure both families draw: PII detection rate against a gain over the unscrubbed models.

x is the recorded detection TPR of ``mia_detection.yaml``, floored at a 1% FNR
because the corpus keeps at least 1% of every PII type. y is a ratio against the
unscrubbed ``scenario0`` arm, so 1.0, drawn dashed, is the level of no scrubbing;
scenario0 itself is that line and is not drawn. A visual has a treatment layer
and may have a reference layer read against it. With ``color_by: series`` the
PII types are the colours and the reference sits behind in open grey; with
``color_by: layer`` the two layers are the colours and the PII types are told
apart by marker shape. ``attack_scores`` draws an attack score itself instead,
on a log-FNR axis labelled as the detection rate, one marker per scrubber.
"""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator, NullFormatter

from .paper import DataError
from .style import COLORS, INK, MARKERS, PII_LABELS, PII_ORDER

# The unscrubbed arm, whose models saw every PII and carry the denominator of every gain.
BASELINE_STRATEGY = "scenario0"
# `privasis_cleaner` is the producer's second spelling of the cleaner the rate file calls `privasis`.
STRATEGY_ALIASES = {
    "privasis_cleaner": "privasis",
    "privasis_cleaner_masked": "privasis_masked",
}
# A rewriter's masked twin masks the spans the rewriter detected instead of
# rewriting them, so it is read at the rewriter's own detection rate.
MASKED_SUFFIX = "_masked"
MIN_FNR_PCT = 1.0
# A scrubber removes a different share of each corpus, so a rate is keyed by the
# corpus a model trained on, which the producer puts first in every model name.
CORPORA = ("privasis", "nemotron")
TREATMENT, REFERENCE = "treatment", "reference"
LAYER_COLORS = {TREATMENT: "#0072B2", REFERENCE: "#D55E00"}
REFERENCE_COLOR = "0.6"
BASELINE_LINE = dict(color="0.55", linewidth=0.8, linestyle=(0, (4, 3)))
# The 1-1.5-2-3-5-7 levels of a decade: a ratio axis spans less than one, where
# matplotlib's decade ticks name none of the levels a reader reads a ratio off.
LOG_LEVELS = (1, 1.5, 2, 3, 5, 7)
# The two halves of a gain an attack panel draws: the unscrubbed models attacked on
# a scrubber's leftover PII (the denominator), and the scrubbed models on their own.
HALVES = ("unscrubbed", "scrubbed")
# One shape per scrubber of an attack panel, in the order named; the unscrubbed arm is the star.
STRATEGY_MARKERS = (*MARKERS, "P", "h", "p", "X")
# Detection rates labelled on the log-FNR axis: even steps of FNR, read as detection.
DETECTION_TICKS = (0, 50, 80, 90, 95, 98, 99)
LABELS = {
    **PII_LABELS,
    BASELINE_STRATEGY: "No scrubbing",
    TREATMENT: "Treatment",
    REFERENCE: "Reference",
    "openpipe": "OpenPipe Mask",
    "openpipe_regen": "OpenPipe Rewrite",
    "piiranha": "PIIRanha",
    "presidio": "Presidio",
    "privacy_filter": "Privacy filter",
    "privasis": "Privasis Cleaner",
    "privasis_cleaner_4b": "Privasis Cleaner 4B",
    "anonymizer_4b": "Anonymizer 4B",
    "regen_lora_2x": "ReGen",
}


def label(value, style=None):
    value = str(value)
    return (style.labels if style else {}).get(value, LABELS.get(value, value))


def parse_detection_rates(raw):
    """The recorded measurements: one row per corpus, PII type and scrubber, floored at the FNR."""
    document = yaml.safe_load(raw)
    if document.get("version") != 1:
        raise DataError("Expected detection-rate file version 1")
    if unknown := set(document["rates"]) - set(CORPORA):
        raise DataError(f"Detection rates are keyed by corpus first; unknown: {sorted(unknown)}")
    frame = pd.DataFrame(
        [
            {
                "corpus": corpus,
                "pii_type": pii,
                "strategy": STRATEGY_ALIASES.get(strategy, strategy),
                "detection_pct": 100 * rate,
            }
            for corpus, types in document["rates"].items()
            for pii, values in types.items()
            for strategy, rate in values.items()
        ]
    )
    if not frame.detection_pct.between(0, 100).all():
        raise DataError("Detection TPR must be in [0, 1]")
    frame["detection_pct"] = frame.detection_pct.clip(upper=100 - MIN_FNR_PCT)
    return frame


def with_detection(frame, rates):
    """``frame`` joined to its detection rates by corpus, strategy and PII type.

    A missing measurement keeps a known rate, and a masked twin takes its
    rewriter's rate, since it masks the spans the rewriter detected.
    """
    rates = rates.rename(columns={"strategy": "rated"})
    return (
        frame.assign(rated=frame.strategy.str.removesuffix(MASKED_SUFFIX))
        .merge(
            rates,
            on=["corpus", "rated", "pii_type"],
            how="left",
            validate="many_to_one",
        )
        .drop(columns="rated")
    )


def select(frame, column, selection):
    """Rows whose ``column`` is selected: every row for "all", or a list every name of which is present."""
    if selection == "all":
        return frame
    if not isinstance(selection, (list, tuple)) or not selection or len(set(selection)) != len(selection):
        raise ValueError(f"{column} selection must be 'all' or a nonempty unique list")
    if missing := set(selection) - set(frame[column]):
        raise DataError(f"Unavailable {column} selections: {sorted(missing)}")
    return frame[frame[column].isin(selection)]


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


def draw(ax, points, style, *, ylabel, error_scale=0.0):
    """Draw ``points`` into ``ax``, place the legend the style asks for, and return its entries.

    ``points`` has one row per layer, strategy and PII type with ``detection_pct``
    and ``gain``, plus ``gain_sd`` when the gain has a spread over draws; a row
    missing either coordinate is not drawn. Bars are ``error_scale`` SDs.
    """
    shown = points.dropna(subset=["detection_pct", "gain"])
    if not shown.layer.eq(TREATMENT).any():
        raise DataError("No drawable point: every selected cell lacks a gain or a detection rate")
    known = [pii for pii in PII_ORDER if pii in set(shown.pii_type)]
    piis = known + sorted(set(shown.pii_type) - set(known))
    by_layer = style.color_by == "layer"
    bars = error_scale * shown.gain_sd.fillna(0) if "gain_sd" in shown else None
    if bars is not None and not by_layer:
        # Bars where they are drawn: the grey reference carries none.
        bars = bars.where(shown.layer.eq(TREATMENT), 0)
    ax.axhline(1.0, zorder=0, **BASELINE_LINE)
    entries, heading = {}, None
    if by_layer:
        colors = {layer: style.colors.get(layer, LAYER_COLORS[layer]) for layer in (TREATMENT, REFERENCE)}
        for i, pii in enumerate(piis):
            for layer, color in colors.items():
                _marks(
                    ax,
                    shown[shown.pii_type.eq(pii) & shown.layer.eq(layer)],
                    bars,
                    MARKERS[i],
                    color,
                    style,
                )
        for layer, color in colors.items():
            if shown.layer.eq(layer).any():
                entries[label(layer, style)] = Patch(color=color)
        for i, pii in enumerate(piis):
            entries[label(pii, style)] = Line2D(
                [],
                [],
                linestyle="none",
                marker=MARKERS[i],
                color=INK,
                markersize=style.marker_size,
            )
    else:
        back = shown[shown.layer.eq(REFERENCE)]
        for i, pii in enumerate(piis):
            marks = back[back.pii_type.eq(pii)]
            # Open and a size larger, behind: a treatment that moved nothing
            # sits inside its own reference ring.
            ax.plot(
                marks.detection_pct,
                marks.gain,
                MARKERS[i],
                linestyle="none",
                markersize=style.marker_size + 1.5,
                markerfacecolor="none",
                markeredgecolor=REFERENCE_COLOR,
                markeredgewidth=0.9,
                zorder=1,
            )
            front = shown[shown.pii_type.eq(pii) & shown.layer.eq(TREATMENT)]
            if not front.empty:
                entries[label(pii, style)] = _marks(
                    ax, front, bars, MARKERS[i], style.colors.get(pii, COLORS[i]), style
                )
        if back.empty:
            heading = "PII Type:"
        else:
            entries[label(REFERENCE, style)] = Line2D(
                [], [], linestyle="none", marker="o", markerfacecolor="none", markeredgecolor=REFERENCE_COLOR,
                markeredgewidth=0.9, markersize=style.marker_size + 1.5,
            )  # fmt: skip
    # Last, after the series: the level they are read against.
    entries[label(BASELINE_STRATEGY, style)] = Line2D([], [], **BASELINE_LINE)
    ax.set(
        xlabel="PII Detection Rate (%)",
        ylabel=ylabel,
        xlim=_detection_limits(shown.detection_pct),
    )
    ax.grid()
    reach = 0 if bars is None else bars
    low, high = _gain_limits(shown.gain - reach, shown.gain + reach, log=style.yscale == "log")
    log_yaxis(ax, low, high) if style.yscale == "log" else ax.set_ylim(low, high)
    if style.legend:
        _legend(ax, entries, style, heading)
    return entries


def bar_rows(totals, style, *, error_scale=0.0):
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
    pairs = [label(strategy, style) for strategy in treatment.strategy]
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


def bars(ax, totals, style, *, ylabel, error_scale=0.0):
    """Draw the bars of ``bar_rows`` side by side per pair and return the legend entries."""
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
        figure_legend(ax.figure, list(entries.values()), list(entries), columns=style.legend_columns)
    return entries


def attack_scores(ax, scores, style, *, ylabel, error_scale=0.0):
    """Draw the detection rate against the attack score, colour per PII type and shape per scrubber.

    ``scores`` has one row per strategy and PII type with ``detection_pct``,
    ``score`` and ``score_sd``; the unscrubbed arm is a filled star at no
    detection. The axis is the FNR on a log scale, reversed and labelled as the
    detection rate, so the scrubbers crowded at 95-99% are told apart. A row
    without a detection rate is not drawn. Returns the legend.
    """
    shown = scores.dropna(subset=["detection_pct", "score"])
    strategies = [s for s in dict.fromkeys(shown.strategy) if s != BASELINE_STRATEGY]
    if not strategies:
        raise DataError("No drawable point: every selected scrubber lacks a score or a detection rate")
    if len(strategies) > len(STRATEGY_MARKERS):
        raise DataError(f"An attack panel tells at most {len(STRATEGY_MARKERS)} scrubbers apart by shape")
    shapes = {**dict(zip(strategies, STRATEGY_MARKERS)), BASELINE_STRATEGY: "*"}
    known = [pii for pii in PII_ORDER if pii in set(shown.pii_type)]
    entries = {}
    for i, pii in enumerate(known + sorted(set(shown.pii_type) - set(known))):
        color = style.colors.get(pii, COLORS[i])
        entries[label(pii, style)] = Line2D([], [], linestyle="none", marker="s", color=color,
                                            markersize=style.marker_size)  # fmt: skip
        for strategy, shape in shapes.items():
            row = shown[shown.pii_type.eq(pii) & shown.strategy.eq(strategy)]
            if row.empty:
                continue
            base = strategy == BASELINE_STRATEGY
            # Open shapes, so that neighbours overlap legibly; lines are drawn as they are.
            filled = base or shape in ("x", "+")
            ax.errorbar(
                100 - row.detection_pct, row.score, yerr=error_scale * row.score_sd.fillna(0), fmt=shape,
                linestyle="none", capsize=0, markersize=style.marker_size * (1.8 if base else 1), color=color,
                markerfacecolor=color if filled else "none", zorder=4 if base else 3,
            )  # fmt: skip
    for strategy, shape in shapes.items():
        base = strategy == BASELINE_STRATEGY
        entries[label(strategy, style) + (" (all PII)" if base else "")] = Line2D(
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
        _legend(ax, entries, style, None)
    return entries


def _marks(ax, selected, bars, marker, color, style):
    if selected.empty:
        return None
    if bars is None:
        (artist,) = ax.plot(
            selected.detection_pct, selected.gain, marker, linestyle="none", markersize=style.marker_size,
            color=color, zorder=3,
        )  # fmt: skip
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


def _legend(ax, entries, style, heading):
    """Inside the panel's empty upper-left corner, or above the figure; the heading is the title."""
    handles, labels = list(entries.values()), list(entries)
    if style.legend == "inside":
        legend = ax.legend(
            handles, labels, loc="upper left", ncol=style.legend_columns or 1, title=heading, frameon=False,
            alignment="left", borderpad=0.1, labelspacing=0.25, handletextpad=0.4,
        )  # fmt: skip
    else:
        legend = figure_legend(ax.figure, handles, labels, columns=style.legend_columns, title=heading)
    if heading:
        legend.get_title().set_fontsize(style.font_size - 1)


def figure_legend(fig, handles, labels, *, columns=None, **kwargs):
    """A legend above the figure in the widest layout, up to ``columns``, that fits its width.

    An overflowing figure legend is drawn past the frame rather than clipped, so
    the layout is measured rather than trusted.
    """
    for count in range(min(columns or len(labels), len(labels)), 0, -1):
        legend = fig.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=count,
            frameon=False,
            **kwargs,
        )
        fig.canvas.draw()
        if count == 1 or legend.get_window_extent().width <= fig.get_window_extent().width:
            return legend
        legend.remove()
