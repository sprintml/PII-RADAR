"""MIA paper visuals from prepared reference losses and RMIA CSVs.

Ports scrub.ipynb and new_mias.ipynb (cells 2–41) into the recipe/watch loop.
RMIA CSVs already contain the reference-ratio attack; the loss attack is
recomputed here from prepared arrays. No inference is rerun.

Every visual plots **leakage gain**: the attack on a treatment's own models over
the attack on the same leftover PII in the unscrubbed baseline's models. A
treatment that removes most PII leaves a small, distinctive residue, and the gain
is how much more exposed that residue is than it would have been with no
scrubbing at all. The two attack scores stay in the exported table; the raw
attack is never the plotted quantity.
"""

from __future__ import annotations

import io
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .data import DataError
from .mia_data import (  # noqa: F401 (load_config: family hook)
    BASELINE_STRATEGY,
    IDENTITY,
    METRICS,
    MIAData,
    attack_metrics,
    fn_csv,
    leakage_gain,
    load_config,
    pool_references,
)
from .paper import PaperPlot, PaperStyle, PaperTable, grid, rc
from .style import COLORS, MARKERS, PII_LABELS, PII_ORDER, paper_style

PRIVASIS_CSV = "privasis/reference_pii_losses/privasis_rmia_4refs_raw.csv"
RANDOM_CSV = "privasis_random/reference_pii_losses/privasis_rmia_4refs_raw.csv"
MEMBERS = "privasis/reference_pii_losses/*/*_members.pkl"
RANDOM_MEMBERS = "privasis_random/reference_pii_losses/*/*_members.pkl"
REWRITTEN_CSV = "privasis_rewritten/reference_pii_losses/privasis_rmia_4refs_raw.csv"
PII_TYPES = ["credit_card|number", "email", "phone_number", "public_ipv4"]
# The tag split: scrubbers that detect and mask PII, against the same scrubbers
# followed by random replacement.
COMPARISON_CSVS = {"Scrubbers": PRIVASIS_CSV, "Random replacement": RANDOM_CSV}
COMPARISON_MEMBERS = {"Scrubbers": MEMBERS, "Random replacement": RANDOM_MEMBERS}
# The rewrite split: models that rewrite the document. PrivASIS rewrites too, so
# it joins them from the scrubber CSV rather than the tag split's panels.
REWRITE_CSVS = {"Rewriters": [REWRITTEN_CSV, PRIVASIS_CSV]}
REWRITE_STRATEGIES = ["scenario0", "privasis", "openpipe_regen", "anonymizer_4b", "regen", "regen_text"]
REWRITE_MEMBERS = {
    "Rewriters": [
        "privasis_rewritten/reference_pii_losses/*/*_members.pkl",
        "privasis/reference_pii_losses/olmo_privasis_privasis/*_members.pkl",
    ]
}
# Detection TPRs withheld from a visual; the rate file still loads them.
HIDE_DETECTION = ("privasis", "privasis_cleaner")
# ReGen's rows load and stay in the sources, but are withheld from the rendered
# visuals until its rewrite run covers every PII type; pass hide_regen: false.
REGEN = "regen"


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
    "scrubadub": "Scrubadub",
    "Random replacement": "Random",
}
ORDER = [
    "scenario0", "redacted", "removed", "random", "shuffle", "regen", "regen_text", "de_regen", "jap_regen",
    "openpipe", "piiranha", "presidio", "privacy_filter", "privasis", "scrubadub",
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


def _metrics(metric, metrics):
    selected = list(metrics) if metrics else [metric]
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(METRICS):
        raise ValueError(f"metrics must be a nonempty unique selection from {METRICS}")
    return selected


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
    columns = []
    if "cohort" in frame:
        columns.append(("cohort", "Treatment"))
    if "metric" in frame and frame.metric.nunique() > 1:
        columns.append(("metric", "Metric"))
    columns += [("strategy", "Strategy"), ("pii_type", "PII type")]
    if "ref_idx" in frame:
        columns.append(("ref_idx", "Reference"))
    columns += [
        ("gain", "Leakage gain"),
        ("gain_sd", "SD"),
        ("mia_pct", "MIA on treated %"),
        ("baseline_pct", "MIA on unscrubbed %"),
        ("valid_draws", "Draws"),
    ]
    if "detection_pct" in frame:
        columns.append(("detection_pct", "Detection TPR %"))
    return columns


def _table(data, name, frame, caption, parameters, columns=None, **kwargs):
    return PaperTable.build(
        data, name, frame, caption, parameters, columns or _summary_columns(frame), labels=LABELS, **kwargs
    )


def _hidden(values):
    hidden = list(HIDE_DETECTION if values is None else values)
    if not all(isinstance(value, str) and value for value in hidden):
        raise ValueError("hide_detection must be a list of strategy names")
    return hidden


def _merge_detection(data, frame, hidden=()):
    # A missing MIA measurement does not erase a known detection rate; a withheld
    # strategy keeps its MIA row and loses only its detection rate.
    merged = frame.merge(data.detection(), on=["strategy", "pii_type"], how="left", validate="many_to_one")
    merged.loc[merged.strategy.isin(list(hidden)), "detection_pct"] = np.nan
    return merged


def _detection_caption(hidden):
    caption = (
        "Detection TPRs are the fixed measurements recorded in the catalog's detection-rate file; "
        "they are not measured fractions of training data removed, and a treatment that replaces "
        "rather than removes PII reuses its scrubber's rate. "
    )
    if hidden:
        caption += f"Detection rates withheld from this visual: {', '.join(sorted(hidden))}. "
    return caption


def _shown(frame, hide_regen):
    """Drop ReGen's rows from a rendered visual; loading and the sources keep them."""
    if not isinstance(hide_regen, bool):
        raise ValueError("hide_regen must be a boolean")
    if not hide_regen or not frame.strategy.eq(REGEN).any():
        return frame, ""
    kept = frame[frame.strategy.ne(REGEN)]
    if kept.empty:
        raise DataError("Hiding ReGen left no measurements; pass hide_regen: false to render it")
    return kept.reset_index(drop=True), f"{LABELS[REGEN]} is measured but withheld from this visual. "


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


def _series_legend(fig, entries, style, *, heading=None):
    if not style.legend or not entries:
        return
    handles, labels = list(entries.values()), list(entries.keys())
    if heading:
        handles = [Line2D([], [], linestyle="none", marker="", label=heading), *handles]
        labels = [heading, *labels]
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=len(labels),
        frameon=False,
    )


# --- RMIA summaries ---------------------------------------------------------------------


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


def _sources(value):
    """One cohort's CSVs: a single path, or a unique list pooled into one panel."""
    sources = [value] if isinstance(value, str) else list(value or [])
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Each cohort must name one CSV or a unique nonempty list of CSVs")
    if any(not isinstance(source, str) or not source for source in sources):
        raise ValueError("CSV paths must be nonempty strings")
    return sources


def _cohort_frame(data, *, csvs, metric):
    """Summarise one cohort, which may pool producers that share a baseline.

    A baseline repeated verbatim by several CSVs is counted once; the same
    identity carrying different scores is a conflict, not a duplicate. Every
    reference is pooled as attack scores within a draw, and the gain is the
    pooled ratio, so the spread over draws is resampling alone.
    """
    frame = pd.concat([data.gains(csv, metric=metric) for csv in csvs], ignore_index=True).drop_duplicates(
        subset=[*IDENTITY, "ref_idx", "bootstrap_idx", "mia", "baseline"], ignore_index=True
    )
    if frame.duplicated([*IDENTITY, "ref_idx", "bootstrap_idx"]).any():
        raise DataError("Pooled CSVs disagree about the same model/dataset/reference/draw")
    frame = pool_references(frame)
    frame["gain"] = leakage_gain(frame.mia, frame.baseline)
    return _summary(frame, ["model", "dataset", "pii_type", "strategy"], metric=metric)


def _rmia_comparison(data, *, csvs, metric, pii_types, strategies):
    frames = [
        _cohort_frame(data, csvs=_sources(sources), metric=metric).assign(cohort=label)
        for label, sources in csvs.items()
    ]
    return _comparison_grid(
        pd.concat(frames, ignore_index=True), metric=metric, pii_types=pii_types, strategies=strategies
    )


def _comparison_caption(metric):
    return (
        f"Leakage gain from RMIA {metric} for each treatment, averaged over resampling draws. "
        "Each draw averages every reference's score on both halves before dividing, so an N-reference "
        "attack counts once and the spread between draws is resampling uncertainty alone. "
        "Gain divides the attack on a treatment's own models by the attack on the same leftover PII in the "
        "unscrubbed models, drawn from the producer's scenario0 false-negative transfer CSV; both runs bootstrap "
        "the same rows from the same seed, so the two attacks divide draw for draw. "
        "1.0 is the unscrubbed baseline, which is its own denominator by construction. "
        "Missing treatment/strategy/PII measurements remain N/A, as does a draw whose baseline attack resolves "
        "nothing at this operating point. "
        "Strategy names are retained from each producer; privasis_cleaner is not assumed to be privasis. "
        "The recipe declares the metric for CSVs that omit its name; SD is descriptive, not a confidence interval."
    )


def _require_metrics(data, csvs, metrics):
    """Several metrics need a metric column or one score column per metric; an unlabeled
    score column would otherwise be silently reused under every requested name."""
    sources = [source for value in csvs.values() for source in _sources(value)]
    for csv in [*sources, *(fn_csv(source) for source in sources)]:
        raw = data.read(csv, lambda payload: pd.read_csv(io.BytesIO(payload)), kind="csv")
        long = "metric" in raw and set(metrics) <= set(raw.metric.dropna())
        wide = set(metrics) <= set(raw.columns)
        if not long and not wide:
            raise DataError(
                f"Multi-metric relation requires either a metric column or columns {metrics} in {csv}; found {list(raw.columns)}"
            )


def table_mia_rmia_detection_relation(
    data=None,
    *,
    error_scale=1.96,
    metric="TPR@5%FPR",
    metrics=None,
    csvs=None,
    pii_types="all",
    strategies="all",
    hide_detection=None,
    hide_regen=True,
    panels="cohort",
):
    if panels not in {"cohort", "pii_type"} or not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("panels must be cohort/pii_type and error_scale finite and nonnegative")
    data = _start(data)
    csvs = _mapping(csvs if csvs is not None else COMPARISON_CSVS, "csvs")
    hidden = _hidden(hide_detection)
    metrics = _metrics(metric, metrics)
    if len(metrics) > 1:
        _require_metrics(data, csvs, metrics)
    frames = [
        _rmia_comparison(data, csvs=csvs, metric=m, pii_types=pii_types, strategies=strategies)
        for m in metrics
    ]
    frame, withheld = _shown(pd.concat(frames, ignore_index=True), hide_regen)
    frame = _correlations(_merge_detection(data, frame, hidden), ["metric", "cohort"])
    return _table(
        data,
        "mia_rmia_detection_relation",
        frame,
        _comparison_caption(", ".join(metrics))
        + f" PII Removal FNR versus leakage gain; bars are {error_scale:g}×SD over draws, not confidence intervals. "
        "Pearson r pools available strategy/PII points within each treatment. "
        + _detection_caption(hidden)
        + withheld,
        dict(
            csvs=csvs,
            metric=metrics[0],
            metrics=metrics,
            pii_types=pii_types,
            strategies=strategies,
            error_scale=error_scale,
            hide_detection=hidden,
            hide_regen=hide_regen,
            panels=panels,
        ),
    )


# --- loss attacks on prepared arrays ---------------------------------------------------------


def _loss_options(options):
    return {
        "signal_column": "pii_losses",
        "num_refs": 4,
        "resamples": 100,
        "sample_fraction": 0.95,
        "seed": 42,
        "pii_types": "all",
        "strategies": "all",
        "exclude": {},
        **options,
    }


def _loss_caption(options):
    caption = (
        "Loss attack on prepared arrays: score = negative summed token loss; "
        "in_out=-1 denotes membership in the reference being attacked. "
        "Each draw is run twice, on the scrubber's own models and on the unscrubbed baseline's models "
        "restricted to the same (user_id, PII type) keys in the same row order, so one permutation draws "
        "the same leftover PII from both and the leakage gain is their ratio. "
        f"{options['num_refs']} references; {options['resamples']} draws each subsample "
        f"{100 * options['sample_fraction']:g}% of all rows without replacement, "
        f"resetting seed {options['seed']} for each reference/PII group. "
        "TPR linearly interpolates the ROC at the requested FPR. "
        "The reference-pooled rows average every reference's score on both halves within a draw and divide "
        "once, so they are not the mean of the per-reference rows and carry no between-reference spread. "
        "SD across resampling draws is descriptive, not a confidence interval. "
        "Draws with only one membership class are unavailable and counted in total_draws. "
    )
    if options["exclude"]:
        caption += (
            "Configured exclusions: "
            + "; ".join(f"{strategy}: {', '.join(types)}" for strategy, types in options["exclude"].items())
            + ". "
        )
    return caption


def _loss_summary(data, *, metric, by_ref, **options):
    """One row per cell, either per reference or with every reference pooled into ``all``.

    The pooled row is not an average of the per-reference rows: it averages the
    references' scores inside each draw and divides once, so an N-reference
    attack counts as one attack and the remaining spread is resampling alone.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    trials = data.loss_trials(**options)
    mia, baseline = trials[metric], trials[f"{metric}_baseline"]
    if baseline.isna().all():
        raise DataError(
            f"No {BASELINE_STRATEGY} baseline pickles match the selected member globs; leakage gain is undefined. "
            "Add the unscrubbed strategy's pickles to members_glob."
        )
    keys = ["model", "dataset", "strategy", "pii_type"]
    frame = trials[[*keys, "ref_idx", "bootstrap_idx"]].assign(mia=mia, baseline=baseline)
    if not by_ref:
        frame = pool_references(frame, keys).assign(ref_idx="all")
    frame["gain"] = leakage_gain(frame.mia, frame.baseline)
    return _summary(frame, [*keys, "ref_idx"], metric=metric)


def table_mia_detection_relation(
    data=None,
    *,
    metric="AUC",
    metrics=None,
    members_glob=MEMBERS,
    members_globs=None,
    panels="pii_type",
    error_scale=1.0,
    columns=2,
    hide_detection=None,
    hide_regen=True,
    **options,
):
    """Detection TPR against the loss attack per reference, plus reference-pooled ``all`` rows.

    ``members_globs`` compares treatments (each pooled over its references);
    ``metrics`` adds one block per attack metric.
    """
    if panels not in {"pii_type", "reference"} or not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("panels must be pii_type/reference and error_scale nonnegative")
    data = _start(data)
    hidden = _hidden(hide_detection)
    metrics = _metrics(metric, metrics)
    cohorts = _mapping(members_globs, "members_globs") if members_globs is not None else {None: members_glob}
    options = _loss_options(options)
    frames = []
    for m in metrics:
        for cohort, pattern in cohorts.items():
            rows = pd.concat(
                [
                    _loss_summary(data, metric=m, by_ref=by_ref, members_glob=pattern, **options)
                    for by_ref in (True, False)
                ],
                ignore_index=True,
            )
            summary = _merge_detection(data, rows, hidden)
            if cohort is not None:
                summary.insert(0, "cohort", cohort)
            frames.append(summary)
    frame, withheld = _shown(pd.concat(frames, ignore_index=True), hide_regen)
    frame = _correlations(frame, [c for c in ("metric", "cohort", "pii_type", "ref_idx") if c in frame])
    return _table(
        data,
        "mia_detection_relation",
        frame,
        f"PII detection FNR (100 − TPR) (%) versus the leakage gain of the loss attack's {', '.join(metrics)}, "
        "joined by scrubber and PII type. Gain divides the attack on the scrubber's own models by the attack on "
        "the same false negatives in the unscrubbed models; 1.0 is the unscrubbed baseline, which is its own "
        f"denominator. Bars are {error_scale:g}×resampling SD, not confidence intervals. "
        "Pearson r is descriptive across the displayed scrubbers within each reference/PII group; "
        "missing detection or attack measurements are omitted from the scatter and retained as N/A in the CSV. "
        "Reference 'all' pools the per-reference draws. "
        + _detection_caption(hidden)
        + withheld
        + _loss_caption(options),
        dict(
            metric=metrics[0],
            metrics=metrics,
            members_glob=members_glob,
            members_globs=members_globs,
            panels=panels,
            error_scale=error_scale,
            columns=columns,
            hide_detection=hidden,
            hide_regen=hide_regen,
            **options,
        ),
    )


# --- plots ------------------------------------------------------------------------------


def _relation_plot(
    table,
    style,
    frame,
    *,
    rows,
    cols,
    series,
    columns,
    row_label,
    col_label,
    series_label,
    heading=None,
    ylim=None,
    ylabel_all=False,
):
    """Detection FNR (x) against leakage gain (y) in a grid of ``rows`` × ``cols`` panels.

    A single row wraps its panels into ``columns``. Panels of the same metric
    share y-limits, which are set explicitly, so grids never share axes. Every
    panel marks gain 1.0, where a treatment's residue is no more exposed than it
    would be without any scrubbing.
    """
    error_scale = table.parameters["error_scale"]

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
    if series in {"pii_type", "strategy"}:
        series_values = values(series)
    else:
        series_values = sorted(frame[series].dropna().unique(), key=lambda v: (isinstance(v, str), str(v)))
    ncols = len(col_values) if len(row_values) > 1 else min(int(columns or len(col_values)), len(col_values))
    count = len(row_values) * len(col_values)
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
                panels.append((ax, panel))
                ax.axhline(1.0, color="0.55", linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
                for i, key in enumerate(series_values):
                    points = panel[panel[series] == key].dropna(subset=["gain", "detection_pct"])
                    if points.empty:
                        continue
                    label = series_label(key, points)
                    artist = ax.errorbar(
                        100 - points.detection_pct,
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
                                (100 - point.detection_pct, point.gain),
                                fontsize=style.font_size - 2,
                            )
                ax.set(
                    title=col_label(col) if row is None or index < ncols else "",
                    xlabel="PII Removal FNR (%)" if index >= count - ncols else "",
                    ylabel=row_label(row) if ylabel_all or index % ncols == 0 else "",
                    xlim=style.xlim or (-3, 103),
                )
                ax.grid()
        for metric in frame.metric.unique():
            selected = [(ax, panel) for ax, panel in panels if (panel.metric == metric).all()]
            limits = style.ylim or ylim
            if limits is None:
                shown = pd.concat([panel for _, panel in selected]).dropna(subset=["gain", "detection_pct"])
                error = error_scale * shown.gain_sd.fillna(0)
                # Gain 1.0 is the reference every panel draws, so it is always in view.
                low, high = float(min(1.0, (shown.gain - error).min())), float(
                    max(1.0, (shown.gain + error).max())
                )
                padding = max(0.05, 0.08 * (high - low))
                limits = (max(0, low - padding), high + padding)
            for ax, _ in selected:
                ax.set_ylim(limits)
        ordered = sorted(legend.items(), key=lambda item: item[1][0])
        _series_legend(fig, {label: artist for label, (_, artist) in ordered}, style, heading=heading)
    return PaperPlot(fig, axes, table, style)


def plot_mia_detection_relation(data=None, *, style=None, **options):
    table = table_mia_detection_relation(data, **options)
    style = style or PaperStyle(width_pt=480)
    frame, parameters = table.data, table.parameters
    multi = len(parameters["metrics"]) > 1

    def metric_label(value):
        # Single-metric layouts have no metric row; label them with the one metric.
        # Two lines, so the metric still fits beside a short panel.
        return f"Leakage Gain\n({parameters['metrics'][0] if value is None else value})"

    def reference_label(value):
        return "All Models" if value == "all" else f"Target Model Index {value}"

    def series_label(key, points):
        if series != "ref_idx":
            return _label(key, style)
        r = points.pearson_r.iloc[0]
        return f"Ref {key}" + (f" (r={r:.2f})" if np.isfinite(r) else " (r=N/A)")

    if "cohort" in frame:
        # Treatments are compared on their reference-pooled rows only.
        shown, series = frame[frame.ref_idx.eq("all")], "pii_type"
        if multi:
            layout = dict(
                rows="cohort",
                cols="metric",
                row_label=lambda c: f"{_label(c, style)} Leakage Gain",
                col_label=str,
            )
        else:
            layout = dict(
                rows=None,
                cols="cohort",
                row_label=metric_label,
                col_label=lambda c: _label(c, style),
                ylabel_all=True,
            )
    elif parameters["panels"] == "reference":
        shown, series = frame, "pii_type"
        layout = dict(
            rows="metric" if multi else None,
            cols="ref_idx",
            row_label=metric_label,
            col_label=reference_label,
            ylabel_all=True,
        )
    else:
        shown, series = frame[frame.ref_idx.ne("all")], "ref_idx"
        layout = dict(
            rows="metric" if multi else None,
            cols="pii_type",
            row_label=metric_label,
            col_label=lambda p: _label(p, style),
            ylabel_all=True,
        )
    return _relation_plot(
        table,
        style,
        shown,
        series=series,
        columns=parameters["columns"],
        series_label=series_label,
        heading="PII Type:" if series == "pii_type" else None,
        **layout,
    )


def plot_mia_rmia_detection_relation(data=None, *, style=None, **options):
    table = table_mia_rmia_detection_relation(data, **options)
    style = style or PaperStyle(width_pt=480)
    metrics = table.parameters["metrics"]
    multi = len(metrics) > 1

    def metric_label(value):
        # A single-metric layout has no metric row; label it with the one metric.
        # Two lines, so the metric still fits beside a short panel.
        return f"Leakage Gain\n({metrics[0] if value is None else value})"

    if table.parameters["panels"] == "pii_type":
        # Few treatments, many strategies: name the strategies in the legend.
        series, heading = "strategy", None
        layout = dict(
            rows="metric" if multi else None,
            cols="pii_type",
            row_label=metric_label,
            col_label=lambda p: _label(p, style),
            ylabel_all=True,
        )
    elif multi:
        series, heading = "pii_type", "PII Type:"
        layout = dict(
            rows="cohort",
            cols="metric",
            row_label=lambda c: f"{_label(c, style)} Leakage Gain",
            col_label=str,
        )
    else:
        series, heading = "pii_type", "PII Type:"
        layout = dict(
            rows=None,
            cols="cohort",
            row_label=metric_label,
            col_label=lambda c: _label(c, style),
            ylabel_all=not style.sharey,
        )
    return _relation_plot(
        table,
        style,
        table.data,
        series=series,
        columns=None,
        series_label=lambda key, _: _label(key, style),
        heading=heading,
        **layout,
    )


# --- registry ----------------------------------------------------------------------------

# Recipe visuals. Several configure one implementation under their own output name:
# the tag split compares scrubbers with their random-replacement variants, the
# rewrite split compares rewriting models on the same documents.
VISUALS = {
    "mia_detection_by_reference": "mia_detection_relation",
    "mia_rmia_detection_relation": "mia_rmia_detection_relation",
    "mia_rmia_detection_relation_by_metric": "mia_rmia_detection_relation",
    "mia_rewrite_detection_by_reference": "mia_detection_relation",
    "mia_rewrite_detection_relation": "mia_rmia_detection_relation",
    "mia_rewrite_detection_relation_by_metric": "mia_rmia_detection_relation",
}
PLOTS = {name: globals()[f"plot_{target}"] for name, target in VISUALS.items()}
TABLES = {name: globals()[f"table_{target}"] for name, target in VISUALS.items()}
