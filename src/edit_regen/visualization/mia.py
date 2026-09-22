"""MIA paper visuals from the RMIA comparison CSVs.

Ports new_mias.ipynb into the recipe/watch loop. The CSVs already contain the
reference-ratio attack; nothing is re-inferred and no prepared loss pickle is
read, so the RMIA attack is the only attack this family reports.

Every visual plots **leakage gain**: the attack on a treatment's own models over
the attack on the same leftover PII in the unscrubbed baseline's models. A
treatment that removes most PII leaves a small, distinctive residue, and the gain
is how much more exposed that residue is than it would have been with no
scrubbing at all. The two attack scores stay in the exported table; the raw
attack is never the plotted quantity.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .data import DataError
from .mia_data import (  # noqa: F401 (load_config: family hook)
    BASELINE_STRATEGY,
    METRICS,
    MIN_FNR_PCT,
    MIAData,
    leakage_gain,
    load_config,
    pool_references,
)
from .paper import PaperPlot, PaperStyle, PaperTable, grid, log_yaxis, rc
from .style import COLORS, MARKERS, PII_LABELS, PII_ORDER, paper_style

SHORT_CSV = "privasis_short/reference_pii_losses/privasis_rmia_4refs_raw.csv"
RANDOM_CSV = "privasis_short_random/reference_pii_losses/privasis_rmia_4refs_raw.csv"
# Every treatment of a run lives in one CSV, and each visual draws one cohort.
# Random replacement never trained an unscrubbed arm, because replacing every
# PII is not "no scrubbing", so it takes its scenario0 point and its gain
# denominator from the run that did.
SCRUBBER_CSVS = {"Scrubbers": SHORT_CSV}
RANDOM_CSVS = {"Random replacement": {"csv": RANDOM_CSV, "unscrubbed_from": SHORT_CSV}}
# The tag split: scrubbers that detect and mask PII. The rewrite split: models
# that rewrite the document. PrivASIS rewrites as well, so it appears in both.
# ReGen-Text is attacked and loaded but left out of the rewrite selection; add
# it back to this list to draw it.
TAG_STRATEGIES = ["scenario0", "openpipe", "piiranha", "presidio", "privacy_filter", "privasis"]
REWRITE_STRATEGIES = ["scenario0", "privasis", "openpipe_regen", "anonymizer_4b"]
PII_TYPES = ["credit_card|number", "email", "phone_number", "public_ipv4", "name"]
# Fallback span for a selection whose rates are all unmeasured; a selection that
# has any is given limits drawn from the rates themselves.
DETECTION_XLIM = (-3, 103)
# Layers of one figure: the cohorts it is about, and a backdrop cohort it is
# read against. A treatment that replaces rather than removes PII reuses its
# scrubber's detection rate, so a backdrop point shares its x with the treatment
# point it belongs to and the two read as one vertical pair.
TREATMENT_LAYER, REFERENCE_LAYER = "treatment", "reference"
REFERENCE_COLOR = "0.6"
# Gain 1.0, the unscrubbed level: one style for the line every panel draws and
# for the legend entry that names it.
BASELINE_LINE = dict(color="0.55", linewidth=0.8, linestyle=(0, (4, 3)))


LABELS = {
    **PII_LABELS,
    "scenario0": "No scrubbing",
    "regen": "ReGen",
    "regen_text": "ReGen-Text",
    "de_regen": "ReGen (DE)",
    "jap_regen": "ReGen (JA)",
    "redacted": "Redacted",
    "removed": "Removed",
    "random": "Random",
    "shuffle": "Shuffled",
    "privacy_filter": "Privacy filter",
    "openpipe": "OpenPipe",
    "piiranha": "PIIRanha",
    "presidio": "Presidio",
    "privasis": "PrivASIS",
    "openpipe_regen": "OpenPipe + ReGen",
    "anonymizer_4b": "Anonymizer 4B",
    "Random replacement": "Random",
}
ORDER = [
    "scenario0", "redacted", "removed", "random", "shuffle", "regen", "regen_text", "de_regen", "jap_regen",
    "openpipe", "piiranha", "presidio", "privacy_filter", "privasis",
    "openpipe_regen", "anonymizer_4b",
]  # fmt: skip


# --- shared helpers -------------------------------------------------------------------


@lru_cache(maxsize=1)
def _default_data():
    return MIAData()


def _start(data):
    data = data or _default_data()
    data.begin()
    return data


def _label(value, style=None):
    value = str(value)
    return (style.labels if style else {}).get(value, LABELS.get(value, value))


def _order(values, order=ORDER):
    """Strategies (or PII types) in the paper's fixed order, unknown names last alphabetically."""
    return sorted(set(values), key=lambda v: (order.index(v) if v in order else len(order), str(v)))


def _piis(values):
    return _order(values, PII_ORDER)


def _mapping(values, name):
    if not isinstance(values, dict) or not values or any(not isinstance(k, str) or not k for k in values):
        raise ValueError(f"{name} must map nonempty labels to inputs")
    return values


def _layer(frame, name):
    return frame[frame.layer.eq(name)]


def _select(frame, *, pii_types, strategies):
    for column, values in (("pii_type", pii_types), ("strategy", strategies)):
        if values == "all":
            continue
        if not isinstance(values, (list, tuple)) or not values or len(set(values)) != len(values):
            raise ValueError(f"{column} selection must be 'all' or a nonempty unique list")
        if missing := set(values) - set(frame[column]):
            raise DataError(f"Unavailable {column} selections: {sorted(missing)}")
        frame = frame[frame[column].isin(values)]
    if frame.empty:
        raise DataError("No measurements match the selected PII types and strategies")
    return frame


def _summary(frame, keys, *, metric):
    """Per-draw leakage gains and their two halves, averaged over the draws of one cell."""
    result = (
        frame.groupby(keys, dropna=False, sort=False)
        .agg(
            gain=("gain", "mean"),
            gain_sd=("gain", "std"),
            mia_pct=("mia", "mean"),
            baseline_pct=("baseline", "mean"),
            valid_draws=("gain", "count"),
            total_draws=("gain", "size"),
        )
        .reset_index()
    )
    result["metric"] = metric
    return result


def _summary_columns(frame):
    columns = [("cohort", "Treatment")]
    if frame.metric.nunique() > 1:
        columns.append(("metric", "Metric"))
    columns += [
        ("strategy", "Strategy"),
        ("pii_type", "PII type"),
        ("gain", "Leakage gain"),
        ("gain_sd", "SD"),
        ("mia_pct", "MIA on treated %"),
        ("baseline_pct", "MIA on unscrubbed %"),
        ("valid_draws", "Draws"),
        ("detection_pct", "Detection TPR %"),
    ]
    return columns


def _merge_detection(data, frame):
    # A missing MIA measurement does not erase a known detection rate.
    return frame.merge(data.detection(), on=["strategy", "pii_type"], how="left", validate="many_to_one")


def _correlations(frame, groups):
    """Descriptive Pearson r between leakage gain and detection within each group; never causal."""
    frame = frame.copy()
    frame["pearson_r"], frame["correlation_points"] = np.nan, 0
    for _, group in frame.groupby(groups, dropna=False, sort=False):
        valid = group[["gain", "detection_pct"]].dropna()
        if len(valid) >= 2 and (valid.std() > 0).all():
            frame.loc[group.index, "pearson_r"] = np.corrcoef(valid.gain, valid.detection_pct)[0, 1]
        frame.loc[group.index, "correlation_points"] = len(valid)
    return frame


def _detection_limits(frame):
    """Span the measured rates with a margin, so no marker sits on the frame.

    The axis is not anchored at 0: with the unscrubbed baseline withheld, the
    lowest point is a real scrubber's rate, and reserving the empty stretch
    below it would push every treatment into the right of the panel.
    """
    rates = frame.detection_pct.dropna()
    if rates.empty:
        return DETECTION_XLIM
    low, high = float(rates.min()), float(rates.max())
    padding = max(1.0, 0.06 * (high - low))
    return low - padding, high + padding


def _series_legend(fig, axes, entries, style, *, heading=None):
    """The series above the figure, or inside the first panel's empty corner.

    ``style.legend_columns`` asks for a width; without one an outside legend
    puts every series on one line and an inside legend stacks them in a single
    column. An outside request is only a starting point, because a narrow figure
    cannot hold it and an overflowing figure legend is drawn past the frame
    rather than clipped, so the widest layout that actually fits is measured.
    Inside the frame the legend clips to its panel, so it is drawn as asked and
    the heading becomes its title rather than a first entry.
    """
    if not style.legend or not entries:
        return
    handles, labels = list(entries.values()), list(entries.keys())
    if style.legend == "inside":
        legend = axes.flat[0].legend(
            handles,
            labels,
            loc="upper left",
            ncol=style.legend_columns or 1,
            title=heading,
            frameon=False,
            alignment="left",
            borderpad=0.1,
            labelspacing=0.25,
            handletextpad=0.4,
        )
        if heading:
            legend.get_title().set_fontsize(style.font_size - 1)
        return
    if heading:
        handles = [Line2D([], [], linestyle="none", marker="", label=heading), *handles]
        labels = [heading, *labels]
    widest = min(style.legend_columns or len(labels), len(labels))
    for columns in range(widest, 0, -1):
        legend = fig.legend(handles, labels, loc="outside upper center", ncol=columns, frameon=False)
        if columns == 1:
            return
        fig.canvas.draw()
        if legend.get_window_extent().width <= fig.get_window_extent().width:
            return
        legend.remove()


# --- RMIA summaries ---------------------------------------------------------------------


def _cohort(value):
    """One cohort's CSV and, when it has no unscrubbed arm, the run that lends it.

    Declaring the lending run rather than inferring it keeps a treatment from
    silently dividing by a baseline that never saw its documents.
    """
    spec = value if isinstance(value, dict) else {"csv": value}
    if unknown := set(spec) - {"csv", "unscrubbed_from"}:
        raise ValueError(f"A cohort takes csv and unscrubbed_from, not {sorted(unknown)}")
    csv, unscrubbed = spec.get("csv"), spec.get("unscrubbed_from")
    if not isinstance(csv, str) or not csv:
        raise ValueError("Each cohort must name one CSV")
    if unscrubbed is not None and (not isinstance(unscrubbed, str) or unscrubbed == csv):
        raise ValueError("unscrubbed_from must name a different CSV")
    return csv, unscrubbed


def _comparison_grid(frame, *, metric, pii_types, strategies):
    """Complete the treatment × strategy × PII grid so absent measurements are explicit N/A rows."""
    identities = frame[["cohort", "strategy", "model", "dataset"]].drop_duplicates()
    if identities.duplicated(["cohort", "strategy"]).any():
        raise DataError("Several model/dataset identities share a comparison strategy")
    full = pd.MultiIndex.from_product(
        [frame.cohort.unique(), frame.strategy.unique(), frame.pii_type.unique()],
        names=["cohort", "strategy", "pii_type"],
    ).to_frame(index=False)
    result = full.merge(frame, how="left", on=["cohort", "strategy", "pii_type"], validate="one_to_one")
    result = _select(result, pii_types=pii_types, strategies=strategies)
    result["metric"] = metric
    result[["valid_draws", "total_draws"]] = result[["valid_draws", "total_draws"]].fillna(0).astype(int)
    return result


def _cohort_frame(data, *, csv, unscrubbed_csv, metric):
    """Summarise one cohort: every reference pooled within a draw, then the ratio.

    Pooling as attack scores before dividing keeps an N-reference RMIA attack one
    attack, so the spread over draws is resampling alone.
    """
    frame = pool_references(data.gains(csv, metric=metric, unscrubbed_csv=unscrubbed_csv))
    frame["gain"] = leakage_gain(frame.mia, frame.baseline)
    return _summary(frame, ["model", "dataset", "pii_type", "strategy"], metric=metric)


def _rmia_comparison(data, *, csvs, metric, pii_types, strategies):
    frames = []
    for label, value in csvs.items():
        csv, unscrubbed = _cohort(value)
        frames.append(
            _cohort_frame(data, csv=csv, unscrubbed_csv=unscrubbed, metric=metric).assign(cohort=label)
        )
    return _comparison_grid(
        pd.concat(frames, ignore_index=True), metric=metric, pii_types=pii_types, strategies=strategies
    )


def _layers(data, *, csvs, reference, metric, pii_types, strategies):
    """The cohorts a visual draws, and the backdrop cohort it is read against.

    Both layers are summarised the same way and live in one frame, so the
    exported table is everything the figure shows; only the layer says which
    cohorts own the panels.
    """
    options = dict(metric=metric, pii_types=pii_types, strategies=strategies)
    frame = _rmia_comparison(data, csvs=csvs, **options).assign(layer=TREATMENT_LAYER)
    if not reference:
        return frame
    if shared := set(reference) & set(csvs):
        raise ValueError(f"A reference cohort needs a label of its own, not {sorted(shared)}")
    backdrop = _rmia_comparison(data, csvs=reference, **options).assign(layer=REFERENCE_LAYER)
    return pd.concat([frame, backdrop], ignore_index=True)


def _reference_caption(reference):
    if not reference:
        return ""
    return (
        "Open grey markers behind each panel are the same attack on the reference cohort ("
        + ", ".join(sorted(reference))
        + "), drawn for comparison only. Both cohorts are plotted at the same measured detection "
        "rates, so a pair shares one vertical and the distance between them is what the treatment "
        "changed about the masking, not how much PII it left behind. "
    )


def _borrowed_caption(csvs):
    borrowed = {label: _cohort(value)[1] for label, value in csvs.items() if _cohort(value)[1]}
    if not borrowed:
        return ""
    return (
        "No unscrubbed arm exists for "
        + ", ".join(sorted(borrowed))
        + ", because replacing every PII is not the absence of scrubbing; its scenario0 point and the "
        "denominator of every gain come from "
        + ", ".join(sorted(set(borrowed.values())))
        + ". That run resampled its own false negatives, so a borrowed denominator is a ratio of attacks "
        "on same-sized leftover sets of the same scrubber, not a draw-for-draw pairing. "
    )


def _comparison_caption(metric, csvs):
    return (
        f"Leakage gain from RMIA {metric} for each treatment, averaged over resampling draws. "
        "Each draw averages every reference's score on both halves before dividing, so an N-reference "
        "attack counts once and the spread between draws is resampling uncertainty alone. "
        "Gain divides the attack on a treatment's own models by the attack on the same leftover PII in the "
        "unscrubbed models, drawn from the producer's scenario0 false-negative transfer CSV. "
        "1.0 is the unscrubbed baseline, which is its own denominator by construction. "
        + _borrowed_caption(csvs)
        + "Missing treatment/strategy/PII measurements remain N/A, as does a draw whose baseline attack "
        "resolves nothing at this operating point. "
        "The recipe declares the metric for CSVs that omit its name; SD is descriptive, "
        "not a confidence interval. "
    )


def _detection_caption():
    return (
        "Detection TPRs are the fixed measurements recorded in the catalog's detection-rate file; "
        "they are not measured fractions of training data removed, and a treatment that replaces "
        "rather than removes PII reuses its scrubber's rate. "
        f"The corpus keeps at least {MIN_FNR_PCT:g}% of every PII type, so a rate above "
        f"{100 - MIN_FNR_PCT:g}% is floored to that FNR. "
    )


def table_mia_detection_relation(
    data=None,
    *,
    error_scale=1.96,
    metric="TPR@5%FPR",
    csvs=None,
    reference=None,
    pii_types=None,
    strategies="all",
    panels="cohort",
):
    if panels not in {"cohort", "pii_type"} or not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("panels must be cohort/pii_type and error_scale finite and nonnegative")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    data = _start(data)
    csvs = _mapping(csvs if csvs is not None else SCRUBBER_CSVS, "csvs")
    reference = _mapping(reference, "reference") if reference else None
    pii_types = PII_TYPES if pii_types is None else pii_types
    frame = _layers(
        data, csvs=csvs, reference=reference, metric=metric, pii_types=pii_types, strategies=strategies
    )
    frame = _correlations(_merge_detection(data, frame), ["metric", "layer", "cohort"])
    # Its point is 0% detection and gain 1.0 by construction, so a selection that
    # leaves it out loses nothing a reader cannot read off the reference line.
    withheld = (
        ""
        if frame.strategy.eq(BASELINE_STRATEGY).any()
        else f"The unscrubbed {BASELINE_STRATEGY} baseline is not among the selected strategies; "
        "the dashed line at gain 1.0 is its level. "
    )
    return _table(
        data,
        "mia_detection_relation",
        frame,
        _comparison_caption(metric, csvs)
        + withheld
        + _reference_caption(reference)
        + f" PII detection rate versus leakage gain; bars are {error_scale:g}×SD over draws, not confidence intervals. "
        "Pearson r pools available strategy/PII points within each treatment. "
        + _detection_caption(),
        dict(
            csvs=csvs,
            reference=reference,
            metric=metric,
            pii_types=pii_types,
            strategies=strategies,
            error_scale=error_scale,
            panels=panels,
        ),
    )


def _table(data, name, frame, caption, parameters):
    return PaperTable.build(data, name, frame, caption, parameters, _summary_columns(frame), labels=LABELS)


# --- plots ------------------------------------------------------------------------------


def _relation_plot(
    table,
    style,
    frame,
    *,
    rows,
    cols,
    series,
    row_label,
    col_label,
    heading=None,
    ylim=None,
    ylabel_all=False,
):
    """Detection rate (x) against leakage gain (y) in a grid of ``rows`` × ``cols`` panels.

    Panels of the same metric share y-limits, which are set explicitly, so grids
    never share axes. Every panel marks gain 1.0, where a treatment's residue is
    no more exposed than it would be without any scrubbing.
    """
    error_scale = table.parameters["error_scale"]
    backdrop, frame = _layer(frame, REFERENCE_LAYER), _layer(frame, TREATMENT_LAYER)

    def values(dimension):
        """Fixed order for PII types and strategies; recipe order for cohorts and metrics."""
        available = frame[dimension].dropna()
        if dimension == "pii_type":
            return _piis(available)
        if dimension == "strategy":
            return _order(available)
        return list(available.unique())

    row_values = values(rows) if rows else [None]
    col_values = values(cols)
    series_values = values(series)
    ncols = len(col_values)
    count = len(row_values) * len(col_values)
    # One span for every panel, taken from the whole figure's rates, so panels
    # stay comparable and a sparse one is not stretched to its own few points.
    limits = _detection_limits(pd.concat([frame, backdrop]))
    if rows:
        style = replace(style, sharey=False)
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, count, columns=ncols, height=2.1 if rows is None else 2.4)
        legend, panels = {}, []
        for r, row in enumerate(row_values):
            for c, col in enumerate(col_values):
                index = r * len(col_values) + c
                ax = axes.flat[index]
                panel = (
                    frame[frame[cols] == col]
                    if row is None
                    else frame[(frame[rows] == row) & (frame[cols] == col)]
                )
                # A backdrop is a cohort of its own, so only the dimensions
                # that are not the cohort narrow it to this panel.
                back = backdrop
                for dimension, value in ((rows, row), (cols, col)):
                    if dimension and dimension != "cohort":
                        back = back[back[dimension] == value]
                panels.append((ax, pd.concat([panel, back])))
                ax.axhline(1.0, zorder=0, **BASELINE_LINE)
                for i, key in enumerate(series_values):
                    # Open and a size larger: a treatment that moved nothing
                    # sits inside its own reference ring.
                    marks = back[back[series] == key].dropna(subset=["gain", "detection_pct"])
                    ax.plot(
                        marks.detection_pct,
                        marks.gain,
                        MARKERS[i % len(MARKERS)],
                        linestyle="none",
                        markersize=style.marker_size + 1.5,
                        markerfacecolor="none",
                        markeredgecolor=REFERENCE_COLOR,
                        markeredgewidth=0.9,
                        zorder=1,
                    )
                for i, key in enumerate(series_values):
                    points = panel[panel[series] == key].dropna(subset=["gain", "detection_pct"])
                    if points.empty:
                        continue
                    label = _label(key, style)
                    artist = ax.errorbar(
                        points.detection_pct,
                        points.gain,
                        yerr=error_scale * points.gain_sd,
                        fmt=MARKERS[i % len(MARKERS)],
                        linestyle="none",
                        capsize=2,
                        markersize=style.marker_size,
                        color=style.colors.get(str(key), COLORS[i % len(COLORS)]),
                        label=label,
                    )
                    # Series order, not the order panels happen to introduce them.
                    legend.setdefault(label, (i, artist))
                    if style.annotate:
                        for point in points.itertuples():
                            ax.annotate(
                                _label(point.strategy, style),
                                (point.detection_pct, point.gain),
                                fontsize=style.font_size - 2,
                            )
                titled = style.panel_titles and (row is None or index < ncols)
                ax.set(
                    title=col_label(col) if titled else "",
                    xlabel="PII Detection Rate (%)" if index >= count - ncols else "",
                    ylabel=row_label(row) if ylabel_all or index % ncols == 0 else "",
                    xlim=style.xlim or limits,
                )
                ax.grid()
        for metric in frame.metric.unique():
            selected = [(ax, panel) for ax, panel in panels if (panel.metric == metric).all()]
            limits = style.ylim or ylim
            if limits is None:
                shown = pd.concat([panel for _, panel in selected]).dropna(subset=["gain", "detection_pct"])
                error = error_scale * shown.gain_sd.fillna(0).where(shown.layer.eq(TREATMENT_LAYER), 0)
                # Gain 1.0 is the reference every panel draws, so it is always in view.
                low, high = float(min(1.0, (shown.gain - error).min())), float(
                    max(1.0, (shown.gain + error).max())
                )
                if style.yscale == "log":
                    # A ratio's margin is a factor, not a distance, and a lower
                    # whisker that reaches 0 has no place on a log axis: the
                    # frame stops at the lowest positive level it must show.
                    reached = pd.concat([shown.gain - error, pd.Series([1.0])])
                    low = float(reached[reached > 0].min())
                    margin = max(1.05, (high / low) ** 0.08)
                    limits = (low / margin, high * margin)
                else:
                    padding = max(0.05, 0.08 * (high - low))
                    limits = (max(0, low - padding), high + padding)
            for ax, _ in selected:
                log_yaxis(ax, limits) if style.yscale == "log" else ax.set_ylim(limits)
        for offset, cohort in enumerate(backdrop.cohort.unique()):
            legend.setdefault(
                _label(cohort, style),
                (
                    len(series_values) + offset,
                    Line2D([], [], linestyle="none", marker="o", markerfacecolor="none",
                           markeredgecolor=REFERENCE_COLOR, markeredgewidth=0.9,
                           markersize=style.marker_size + 1.5),
                ),
            )  # fmt: skip
        # Last, after the series and any backdrop: the level they are read against.
        legend.setdefault(
            _label(BASELINE_STRATEGY, style),
            (len(series_values) + backdrop.cohort.nunique(), Line2D([], [], **BASELINE_LINE)),
        )
        ordered = sorted(legend.items(), key=lambda item: item[1][0])
        _series_legend(
            fig, axes, {label: artist for label, (_, artist) in ordered}, style, heading=heading
        )
    return PaperPlot(fig, axes, table, style)


def plot_mia_detection_relation(data=None, *, style=None, **options):
    table = table_mia_detection_relation(data, **options)
    style = style or PaperStyle(width_pt=480)
    # A cohort that does not vary needs no axis of its own; the panel title names
    # it, and a recipe drawing several still faces them along the rows.
    cohorts = "cohort" if _layer(table.data, TREATMENT_LAYER).cohort.nunique() > 1 else None
    # A backdrop cohort joins the legend, so the PII types are no longer all of
    # it: the heading goes and the labels stand on their own.
    referenced = table.data.layer.eq(REFERENCE_LAYER).any()

    if table.parameters["panels"] == "pii_type":
        # Few models, many PII types: name the models in the legend and give each
        # PII type a panel.
        series, heading = "strategy", None
        layout = dict(
            rows=cohorts,
            cols="pii_type",
            row_label=lambda c: "Leakage Gain" if c is None else f"{_label(c, style)} Leakage Gain",
            col_label=lambda p: _label(p, style),
            ylabel_all=True,
        )
    else:
        # One panel per cohort, one series per PII type. The metric is named in
        # the prose, not on the axis.
        series, heading = "pii_type", None if referenced else "PII Type:"
        layout = dict(
            rows=None,
            cols="cohort",
            row_label=lambda _: "Leakage Gain",
            col_label=lambda c: _label(c, style),
            ylabel_all=not style.sharey,
        )
    return _relation_plot(table, style, table.data, series=series, heading=heading, **layout)


# --- registry ----------------------------------------------------------------------------

# Recipe visuals, all one implementation under their own output name and cohort:
# the tag scrubbers that detect and mask, the models that rewrite the document,
# and the same tag scrubbers followed by random replacement.
VISUALS = {
    "mia_scrubber_detection_relation": "mia_detection_relation",
    "mia_rewrite_detection_relation": "mia_detection_relation",
    "mia_random_detection_relation": "mia_detection_relation",
}
PLOTS = {name: globals()[f"plot_{target}"] for name, target in VISUALS.items()}
TABLES = {name: globals()[f"table_{target}"] for name, target in VISUALS.items()}
