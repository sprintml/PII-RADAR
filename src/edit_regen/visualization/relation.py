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
``exposure`` draws one point per method instead: its detection rate against the
share of all PII the attack reaches, or against its gain over every PII type,
the highlighted method a star. ``agreement`` draws the gain of one target model
against another's, one point per scrubber and PII type, around the diagonal.
"""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator, NullFormatter, NullLocator
from matplotlib.transforms import ScaledTranslation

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
# nemotron_{gpt,claude,qwen} are the nemotron corpus's documents whose story template
# GPT, Claude or Qwen wrote: the same models, attacked and rated on that share alone.
CORPORA = ("privasis", "nemotron", "benchmark_stories", "nemotron_gpt", "nemotron_claude", "nemotron_qwen")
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
# The methods that mask what they detect; every other one rewrites it. A masked twin masks too.
MASKING = ("openpipe", "piiranha", "presidio", "privacy_filter")
# An exposure panel's y: linear to 1%, log above, the linear stretch as tall as matplotlib's
# symlog with linscale 0.7. The methods take the axis to EXPOSURE_TOP at least; the unscrubbed
# level sits EXPOSURE_GAP decades above that, past a break, and the axis ends EXPOSURE_HEADROOM above it.
EXPOSURE_LINEAR = 0.7 / 0.9
EXPOSURE_TICKS = (0, 0.5, 1, 2, 5, 10)
EXPOSURE_TOP = 11
EXPOSURE_GAP, EXPOSURE_HEADROOM = 0.3, 0.2
# The options of an exposure panel that its drawer takes rather than its data.
EXPOSURE_DRAWING = ("highlight", "names", "places", "detection_from", "frontier_without", "arrow_from", "arrow_label_at")
# The headings an exposure legend lists the methods under, set in bold.
METHOD_KINDS = ("Masking", "Rewriting")
# A per-method gain panel's y starts at most here, below the unscrubbed 1.0 and the name under its line.
GAIN_FLOOR = 0.75
# An exposure panel's colour per method, a tool's masking and rewriting alike; `style.colors` overrides
# it, a method in neither is grey. Drawn at EXPOSURE_ALPHA, so the solid star stays in front.
EXPOSURE_COLORS = {
    "regen_lora_2x_masked": "#F28E9E", "regen_new_better_masked": "#F28E9E", "privacy_filter": "#009E73",
    "openpipe": "#0072B2", "openpipe_regen": "#0072B2",
    "piiranha": "#8E6BBE", "presidio": "#7F7F7F", "anonymizer_4b": "#8C564B", "privasis": "#F2C12E",
    "privasis_cleaner_4b": "#B07D00",
}  # fmt: skip
EXPOSURE_ALPHA = 0.75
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
}


def label(value, style=None):
    """A value's name in a figure: the style's, then ``LABELS``, then any ReGen revision as ours."""
    value = str(value)
    if value.startswith("regen_"):
        default = "PII-RADAR (detection+masking)" if value.endswith("_masked") else "PII-RADAR"
    else:
        default = LABELS.get(value, value)
    return (style.labels if style else {}).get(value, default)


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


def agreement(ax, points, style, *, ylabel, error_scale=0.0):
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
                va="top", rotation=45, rotation_mode="anchor", color="0.35", fontsize=style.font_size - 2)
    known = [pii for pii in PII_ORDER if pii in set(paired.pii_type)]
    entries = {}
    for i, pii in enumerate(known + sorted(set(paired.pii_type) - set(known))):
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
        _legend(ax, entries, style, "PII Type:")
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


def exposure(ax, points, style, *, ylabel, highlight, value="exposure_pct", names="all", places=None,
             detection_from=70, frontier_without=None, arrow_from=None, arrow_label_at=0.5):
    """Draw each method's detection rate against its exposure, ``highlight`` a red star named in red.

    ``value`` is the column drawn on y: ``exposure_pct``, or ``gain`` for a
    method's gain over every PII type (``kind: method_gain``), on a linear axis
    from below the unscrubbed 1.0, whose name then sits under its line at the left.

    The others are filled circles (masking) or diamonds (rewriting) in their
    ``EXPOSURE_COLORS``. A method is named in its colour beside its point when
    ``names`` is "all" or lists it, and in the legend otherwise, under its kind;
    "highlight" names only the star. ``places`` sets a name's offset from its
    point in points, ``[dx, dy, align]``, with a fourth item ``leader`` for a
    line to it; a method not placed is named on its left. The y axis is linear to 1% and log
    above, so the methods near zero read as near zero and the rest keep apart.
    The unscrubbed level is the dashed line named "No scrubbing", past a break
    in the axis so that its height does not press the methods together. With
    ``frontier_without`` the prior methods (all but the highlight and those
    listed) get their Pareto frontier, the region it dominates shaded. With
    ``arrow_from`` an arrow runs from that method to the star, labelled with how
    many times lower the star's exposure is, ``arrow_label_at`` of the way up it.
    """
    base = points[points.strategy.eq(BASELINE_STRATEGY)][value]
    points = points[points.strategy.ne(BASELINE_STRATEGY)]
    if highlight not in set(points.strategy):
        raise DataError(f"{highlight} is not among the drawn methods")
    if isinstance(names, str) and names not in ("all", "highlight"):
        raise ValueError('names must be "all", "highlight" or a list of methods')
    named = set(points.strategy) if names == "all" else set() if names == "highlight" else set(names)
    places = places or {}
    colors = {**EXPOSURE_COLORS, **style.colors}
    for _, row in points.iterrows():
        ours = row.strategy == highlight
        color = COLORS[2] if ours else colors.get(row.strategy, REFERENCE_COLOR)
        if ours:
            ax.plot(row.detection_pct, row[value], "*", markersize=2.3 * style.marker_size, color=color,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=5)  # fmt: skip
        else:
            ax.plot(row.detection_pct, row[value], **_exposure_marker(row.strategy, color, style))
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
    entries, heading = {}, Line2D([], [], linestyle="none")
    unnamed = {label(name, style): name for name in points.strategy if name != highlight and name not in named}
    for kind, masks in zip(METHOD_KINDS, (True, False)):
        methods = {text: name for text, name in sorted(unnamed.items(), key=lambda item: item[0].casefold())
                   if _masks(name) == masks}
        if methods:
            if entries:  # two blank rows between the kinds
                entries[" "] = heading
                entries["  "] = heading
            entries[kind] = heading
            entries.update({text: Line2D([], [], **_exposure_marker(name, colors.get(name, REFERENCE_COLOR), style))
                            for text, name in methods.items()})  # fmt: skip
    if style.legend and entries:
        _legend(ax, entries, style, None)
    return entries


def _exposure_yaxis(ax, values, level):
    """Linear to 1%, log above, to EXPOSURE_TOP at least; an unscrubbed ``level`` above that sits past a break.

    Returns the top of the methods' stretch.
    """
    top = max(EXPOSURE_TOP, 1.4 * float(values.max()))
    if level is None or level <= top:
        ax.set_yscale("function", functions=(_exposure_scale, _exposure_unscale))
        ax.set_ylim(0, top if level is None else max(top, 1.2 * level))
    else:
        forward, inverse = _broken_scale(top, level)
        ax.set_yscale("function", functions=(forward, inverse))
        ax.set_ylim(0, float(inverse(forward(level) + EXPOSURE_HEADROOM)))
        _axis_break(ax, inverse, _exposure_scale(top))
    ticks = [tick for tick in EXPOSURE_TICKS if tick <= top] + ([level] if level is not None else [])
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


def _exposure_marker(strategy, color, style):
    return dict(linestyle="none", marker="o" if _masks(strategy) else "D", markersize=1.1 * style.marker_size,
                markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.6, alpha=EXPOSURE_ALPHA, zorder=3)


def _masks(strategy):
    return strategy in MASKING or strategy.endswith(MASKED_SUFFIX)


def _exposure_scale(values):
    """Linear to 1, log above, in decades."""
    values = np.asarray(values, dtype=float)
    return np.where(values <= 1, EXPOSURE_LINEAR * values, EXPOSURE_LINEAR + np.log10(np.maximum(values, 1)))


def _exposure_unscale(scaled):
    scaled = np.asarray(scaled, dtype=float)
    return np.where(scaled <= EXPOSURE_LINEAR, scaled / EXPOSURE_LINEAR,
                    10 ** (np.maximum(scaled, EXPOSURE_LINEAR) - EXPOSURE_LINEAR))  # fmt: skip


def _broken_scale(top, level):
    """The exposure scale to ``top``, then ``top`` to ``level`` squeezed into the gap, and on at that rate."""
    start = float(_exposure_scale(top))
    rate = EXPOSURE_GAP / (float(_exposure_scale(level)) - start)

    def forward(values):
        scaled = _exposure_scale(values)
        return np.where(scaled <= start, scaled, start + (scaled - start) * rate)

    def inverse(scaled):
        scaled = np.asarray(scaled, dtype=float)
        return _exposure_unscale(np.where(scaled <= start, scaled, start + (scaled - start) / rate))

    return forward, inverse


def _axis_break(ax, inverse, start):
    """Two slashes across the y axis in the gap above ``start``, with the axis line cut between them."""
    low, high = start + 0.25 * EXPOSURE_GAP, start + 0.75 * EXPOSURE_GAP
    spine = ax.get_yaxis_transform()
    # The cut ends half a line width inside the axes, just past the spine, so nothing drawn in the panel is cut.
    inside = ScaledTranslation(ax.spines["left"].get_linewidth() / 144, 0, ax.figure.dpi_scale_trans)
    ax.add_patch(Rectangle((-0.02, float(inverse(low))), 0.02, float(inverse(high) - inverse(low)),
                           transform=spine + inside, facecolor=ax.get_facecolor(), edgecolor="none", clip_on=False,
                           zorder=3))  # fmt: skip
    for edge in (low, high):
        ax.plot([-0.018, 0.018], [float(inverse(edge - 0.04)), float(inverse(edge + 0.04))], transform=spine,
                color="black", linewidth=0.6, clip_on=False, zorder=4)  # fmt: skip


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
    """Inside the panel's empty upper-left corner, in a column right of the figure, or above it;
    the heading is the title."""
    handles, labels = list(entries.values()), list(entries)
    if style.legend == "right":
        legend = ax.figure.legend(
            handles, labels, loc="outside right center", ncol=style.legend_columns or 1, title=heading,
            frameon=False, handletextpad=0.3, labelspacing=0.35, borderaxespad=1.0, borderpad=0.1
        )  # fmt: skip
    elif style.legend == "inside":
        legend = ax.legend(
            handles, labels, loc="upper left", ncol=style.legend_columns or 1, title=heading, frameon=False,
            alignment="left", borderpad=0.1, labelspacing=0.25, handletextpad=0.4,
        )  # fmt: skip
    else:
        legend = figure_legend(ax.figure, handles, labels, columns=style.legend_columns, title=heading)
    if heading:
        legend.get_title().set_fontsize(style.font_size - 1)
    for text in legend.get_texts():
        if text.get_text() in METHOD_KINDS:
            text.set_fontweight("bold")
    return legend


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
