"""MIA paper visuals from prepared reference losses and RMIA CSVs.

Ports scrub.ipynb and new_mias.ipynb (cells 2–41) into the recipe/watch loop.
RMIA CSVs already contain the reference-ratio attack; the loss attack is
recomputed here from prepared arrays. No inference is rerun.
"""

from __future__ import annotations

import io
from dataclasses import replace
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .data import DataError
from .mia_data import METRICS, MIAData, attack_metrics, load_config, pool_pairs  # noqa: F401 (load_config: family hook)
from .paper import PaperPlot, PaperStyle, PaperTable, grid, rc
from .style import paper_style

ONION_CSV = "onion_w_benign/reference_pii_losses/smol_rmia_6refs_raw.csv"
PRIVASIS_CSV = "privasis/reference_pii_losses/privasis_rmia_4refs_raw.csv"
RANDOM_CSV = "privasis_random/reference_pii_losses/privasis_rmia_4refs_raw.csv"
MEMBERS = "privasis/reference_pii_losses/*/*_members.pkl"
RANDOM_MEMBERS = "privasis_random/reference_pii_losses/*/*_members.pkl"
PII_TYPES = ["credit_card|number", "email", "phone_number", "public_ipv4"]
COMPARISON_CSVS = {"Scrubbers": PRIVASIS_CSV, "Random replacement": RANDOM_CSV}
COMPARISON_MEMBERS = {"Scrubbers": MEMBERS, "Random replacement": RANDOM_MEMBERS}


def _pair(root, model, dataset):
    return [
        f"{root}/reference_pii_losses/{model}/{dataset.format(part=part)}.pkl"
        for part in ("members", "non_members")
    ]


SCRUBBER_COHORTS = {
    "Scrubbed": _pair("privasis", "olmo_privasis_openpipe", "privasis_openpipe_{part}"),
    "Random": _pair("privasis_random", "olmo_privasis_random_openpipe", "privasis_random_openpipe_{part}"),
}
LANGUAGE_COHORTS = {
    label: f"onion_w_benign/reference_pii_losses/smol_text_pretrain/{stem}_members.pkl"
    for label, stem in (("P4Ms", "onion_text_pretrain"), ("DE", "onion_de"), ("JA", "onion_jap"))
}
REDACTION_COHORTS = {
    "0%": _pair("onion_w_benign", "smol_text_pretrain", "onion_text_pretrain_{part}"),
    "50%": _pair("onion_w_benign", "smol_text_pretrain_half", "onion_text_pretrain_{part}_half_w_pii"),
    "95%": _pair("onion_w_benign", "smol_text_pretrain_95", "onion_text_pretrain_{part}_95_w_pii"),
}
LABELS = {
    "scenario0": "No scrubbing",
    "birth_place|city": "Birthplace",
    "birthdate": "Birth date",
    "credit_card|number": "Credit card",
    "email": "Email",
    "phone_number": "Phone",
    "public_ipv4": "IPv4",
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
    "scrubadub": "Scrubadub",
    "Random replacement": "Random",
}
ORDER = [
    "scenario0", "redacted", "removed", "random", "shuffle", "regen", "de_regen", "jap_regen",
    "openpipe", "piiranha", "presidio", "privacy_filter", "privasis", "scrubadub",
]  # fmt: skip
COLORS = ["#6F777C", "#D55E00", "#139FCD", "#8A5FA8", "#009E73", "#C18B19", "#052B38", "#CC79A7"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<"]
LOSS_LABELS = {
    "out_token_mean": "Mean token loss (out references)",
    "L_in": "Summed loss (mean over in references)",
    "L_out": "Summed loss (mean over out references)",
    "LR_mean": "Mean signed reference loss",
    "LR_sum": "Sum of signed reference losses",
    "reference": "Summed token loss",
}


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


def _order(values):
    return sorted(set(values), key=lambda v: (ORDER.index(v) if v in ORDER else len(ORDER), str(v)))


def _mapping(values, name):
    if not isinstance(values, dict) or not values or any(not isinstance(k, str) or not k for k in values):
        raise ValueError(f"{name} must map nonempty labels to inputs")
    return values


def _metrics(metric, metrics):
    selected = list(metrics) if metrics else [metric]
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(METRICS):
        raise ValueError(f"metrics must be a nonempty unique selection from {METRICS}")
    return selected


def _select(frame, *, pii_types, strategies, baseline=False):
    for column, values in (("pii_type", pii_types), ("strategy", strategies)):
        if values == "all":
            continue
        if not isinstance(values, (list, tuple)) or not values or len(set(values)) != len(values):
            raise ValueError(f"{column} selection must be 'all' or a nonempty unique list")
        if missing := set(values) - set(frame[column]):
            raise DataError(f"Unavailable {column} selections: {sorted(missing)}")
        allowed = [*values, "scenario0"] if baseline and column == "strategy" else values
        frame = frame[frame[column].isin(allowed)]
    if frame.empty:
        raise DataError("No measurements match the selected PII types and strategies")
    return frame


def _summary(frame, keys, *, metric):
    result = (
        frame.groupby(keys, dropna=False, sort=False)
        .score.agg(mean_pct="mean", std_pct="std", valid_draws="count", total_draws="size")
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
    if "protection_pct" in frame:
        columns.append(("protection_pct", "Protection %"))
    columns += [("mean_pct", "MIA %"), ("std_pct", "SD (pp)"), ("valid_draws", "Draws")]
    if "detection_pct" in frame:
        columns.append(("detection_pct", "Detection TPR %"))
    return columns


def _table(data, name, frame, caption, parameters, columns=None, **kwargs):
    return PaperTable.build(
        data, name, frame, caption, parameters, columns or _summary_columns(frame), labels=LABELS, **kwargs
    )


def _merge_detection(data, frame):
    # A missing MIA measurement does not erase a known detection rate.
    return frame.merge(data.detection(), on=["strategy", "pii_type"], how="left", validate="many_to_one")


def _correlations(frame, groups):
    """Descriptive Pearson r between MIA and detection within each group; never causal."""
    frame = frame.copy()
    frame["pearson_r"], frame["correlation_points"] = np.nan, 0
    for _, group in frame.groupby(groups, dropna=False, sort=False):
        valid = group[["mean_pct", "detection_pct"]].dropna()
        if len(valid) >= 2 and (valid.std() > 0).all():
            frame.loc[group.index, "pearson_r"] = np.corrcoef(valid.mean_pct, valid.detection_pct)[0, 1]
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
        columnspacing=1.2,
        handletextpad=0.4,
    )


def _heatmap(ax, fig, matrix, style, title, *, signed=False, cmap="YlOrRd"):
    values = matrix.to_numpy(float)
    if signed:
        limit = max(float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 0, 1e-12)
        vmin, vmax, cmap, digits = -limit, limit, "RdBu_r", 2
    else:
        vmin, vmax, limit, digits = 0, 100, 100, 1
    artist = ax.imshow(
        values, aspect="auto", cmap=plt.get_cmap(cmap).with_extremes(bad="#E7E8E9"), vmin=vmin, vmax=vmax
    )
    ax.set_xticks(
        range(len(matrix.columns)), [_label(v, style) for v in matrix.columns], rotation=40, ha="right"
    )
    ax.set_yticks(range(len(matrix.index)), [_label(v, style) for v in matrix.index])
    ax.set_title(title)
    for (row, col), value in np.ndenumerate(values):
        if style.annotate or not np.isfinite(value):
            ax.text(
                col,
                row,
                f"{value:.{digits}f}" if np.isfinite(value) else "N/A",
                ha="center",
                va="center",
                fontsize=style.font_size - 1,
                color="white" if abs(value) > 0.65 * limit else "#17252D",
            )
    fig.colorbar(artist, ax=ax, shrink=0.75, pad=0.02)


# --- RMIA summaries ---------------------------------------------------------------------


def table_mia_redaction(
    data=None,
    *,
    csv=ONION_CSV,
    metric="TPR@5%FPR",
    pii_types="all",
    strategies="all",
    pair_pooling=True,
    columns=3,
):
    data = _start(data)
    frame = data.results(csv, metric=metric, family="redaction")
    frame = _select(frame, pii_types=pii_types, strategies=strategies, baseline=True)
    alignment = ", ".join(frame.bootstrap_alignment.unique())
    if pair_pooling:
        frame = pool_pairs(frame)
    result = _summary(frame, ["model", "dataset", "pii_type", "strategy", "protection_pct"], metric=metric)
    return _table(
        data,
        "mia_redaction",
        result,
        f"RMIA {metric} (%) versus configured PII protection percentage. "
        f"Mean ± SD across {'adjacent-pair averages of ' if pair_pooling else ''}reference/resampling draws; "
        "SD describes these draws, not a confidence interval or independent training runs. "
        f"Resamples aligned by {alignment}. Baseline is shown separately at 0%. "
        "The CSV's metric is declared by the recipe because older producers omit it.",
        dict(
            csv=str(csv),
            metric=metric,
            pii_types=pii_types,
            strategies=strategies,
            pair_pooling=pair_pooling,
            columns=columns,
        ),
    )


def _scrubber_grid(data, *, csv, metric, pair_pooling):
    """Per-scrubber summary on the complete strategy × PII grid, so a known
    strategy with no samples of a PII type is explicitly N/A, not dropped."""
    frame = data.results(csv, metric=metric, family="scrubber")
    if pair_pooling:
        frame = pool_pairs(frame)
    result = _summary(frame, ["model", "dataset", "pii_type", "strategy"], metric=metric)
    identities = result[["strategy", "model", "dataset"]].drop_duplicates()
    if identities.strategy.duplicated().any():
        raise DataError("Several model/dataset identities share a strategy; select one comparison CSV")
    full = identities.merge(pd.DataFrame({"pii_type": frame.pii_type.unique()}), how="cross")
    result = full.merge(
        result, on=["strategy", "model", "dataset", "pii_type"], how="left", validate="one_to_one"
    )
    result["metric"] = metric
    result[["valid_draws", "total_draws"]] = result[["valid_draws", "total_draws"]].fillna(0).astype(int)
    return result


def table_mia_scrubbers(
    data=None,
    *,
    csv=PRIVASIS_CSV,
    metric="TPR@5%FPR",
    pii_types="all",
    strategies="all",
    pair_pooling=False,
    show_detection=True,
):
    data = _start(data)
    result = _select(
        _scrubber_grid(data, csv=csv, metric=metric, pair_pooling=pair_pooling),
        pii_types=pii_types,
        strategies=strategies,
    )
    if show_detection:
        result = _merge_detection(data, result)
    return _table(
        data,
        "mia_scrubbers",
        result,
        f"RMIA {metric} (%) by scrubber and PII type, averaged across "
        f"{'paired ' if pair_pooling else ''}reference/resampling draws. Missing measurements are N/A, not zero. "
        + (
            "Detection TPRs are the fixed measurements transcribed from scrub.ipynb cell 5; they are not measured fractions of training data removed. "
            if show_detection
            else ""
        )
        + "The selected metric comes from the recipe; older CSVs omit its name.",
        dict(
            csv=str(csv),
            metric=metric,
            pii_types=pii_types,
            strategies=strategies,
            pair_pooling=pair_pooling,
            show_detection=show_detection,
        ),
    )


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


def _rmia_comparison(data, *, csvs, metric, pii_types, strategies, pair_pooling):
    frames = [
        _scrubber_grid(data, csv=csv, metric=metric, pair_pooling=pair_pooling).assign(cohort=label)
        for label, csv in csvs.items()
    ]
    return _comparison_grid(
        pd.concat(frames, ignore_index=True), metric=metric, pii_types=pii_types, strategies=strategies
    )


def _comparison_caption(metric, pair_pooling):
    return (
        f"RMIA {metric} (%) for each treatment, averaged over {'paired ' if pair_pooling else ''}reference/resampling draws. "
        "Panels share a 0–100% scale. Missing treatment/strategy/PII measurements remain N/A. "
        "Strategy names are retained from each producer; privasis_cleaner is not assumed to be privasis. "
        "The recipe declares the metric for CSVs that omit its name; SD is descriptive, not a confidence interval."
    )


def table_mia_rmia_comparison(
    data=None, *, csvs=None, metric="TPR@5%FPR", pii_types="all", strategies="all", pair_pooling=False
):
    data = _start(data)
    csvs = _mapping(csvs if csvs is not None else COMPARISON_CSVS, "csvs")
    frame = _rmia_comparison(
        data, csvs=csvs, metric=metric, pii_types=pii_types, strategies=strategies, pair_pooling=pair_pooling
    )
    return _table(
        data,
        "mia_rmia_comparison",
        frame,
        _comparison_caption(metric, pair_pooling),
        dict(csvs=csvs, metric=metric, pii_types=pii_types, strategies=strategies, pair_pooling=pair_pooling),
    )


def _require_metrics(data, csvs, metrics):
    """Several metrics need a metric column or one score column per metric; an unlabeled
    score column would otherwise be silently reused under every requested name."""
    for csv in csvs.values():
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
    pair_pooling=False,
):
    if not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("error_scale must be finite and nonnegative")
    data = _start(data)
    csvs = _mapping(csvs if csvs is not None else COMPARISON_CSVS, "csvs")
    metrics = _metrics(metric, metrics)
    if len(metrics) > 1:
        _require_metrics(data, csvs, metrics)
    frames = [
        _rmia_comparison(
            data, csvs=csvs, metric=m, pii_types=pii_types, strategies=strategies, pair_pooling=pair_pooling
        )
        for m in metrics
    ]
    frame = _correlations(_merge_detection(data, pd.concat(frames, ignore_index=True)), ["metric", "cohort"])
    return _table(
        data,
        "mia_rmia_detection_relation",
        frame,
        _comparison_caption(", ".join(metrics), pair_pooling)
        + f" PII Removal FNR versus RMIA; bars are {error_scale:g}×SD, not confidence intervals. "
        "Pearson r pools available strategy/PII points within each treatment. "
        "Both treatments use the scrubber's measured detection TPR from scrub.ipynb cell 5; "
        "this is not a measured removal rate for random replacement.",
        dict(
            csvs=csvs,
            metric=metrics[0],
            metrics=metrics,
            pii_types=pii_types,
            strategies=strategies,
            pair_pooling=pair_pooling,
            error_scale=error_scale,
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
        f"{options['num_refs']} references; {options['resamples']} draws each subsample "
        f"{100 * options['sample_fraction']:g}% of all rows without replacement, "
        f"resetting seed {options['seed']} for each reference/PII group. "
        "TPR linearly interpolates the ROC at the requested FPR. "
        "SD across resampling/reference draws is descriptive, not a confidence interval. "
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
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    trials = data.loss_trials(**options)
    keys = ["model", "dataset", "strategy", "pii_type"] + (["ref_idx"] if by_ref else [])
    return _summary(trials.assign(score=trials[metric]), keys, metric=metric)


def table_mia_loss_attack(data=None, *, metric="TPR@5%FPR", members_glob=MEMBERS, **options):
    data = _start(data)
    options = _loss_options(options)
    result = _loss_summary(data, metric=metric, by_ref=False, members_glob=members_glob, **options)
    return _table(
        data,
        "mia_loss_attack",
        result,
        f"{metric} (%). " + _loss_caption(options),
        dict(metric=metric, members_glob=members_glob, **options),
    )


def table_mia_loss_comparison(
    data=None,
    *,
    members_globs=None,
    metric="TPR@5%FPR",
    pii_types=PII_TYPES,
    strategies=("openpipe", "piiranha", "presidio"),
    signal_column="pii_losses",
    num_refs=4,
):
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    data = _start(data)
    members_globs = _mapping(
        members_globs if members_globs is not None else COMPARISON_MEMBERS, "members_globs"
    )
    frames = []
    for label, pattern in members_globs.items():
        trials = data.loss_trials(
            members_glob=pattern,
            signal_column=signal_column,
            num_refs=num_refs,
            resamples=1,
            sample_fraction=1,
            pii_types=pii_types,
            strategies=strategies,
        )
        summary = _summary(
            trials.assign(score=trials[metric]), ["model", "dataset", "strategy", "pii_type"], metric=metric
        )
        frames.append(summary.assign(cohort=label))
    frame = _comparison_grid(
        pd.concat(frames, ignore_index=True), metric=metric, pii_types=pii_types, strategies=strategies
    )
    return _table(
        data,
        "mia_loss_comparison",
        frame,
        f"Loss-attack {metric} (%) on each treatment's entire available cohort. "
        f"Score = negative summed token loss; in_out=-1 denotes membership. Mean ± SD across {num_refs} references, "
        "without subsampling. TPR linearly interpolates the ROC. Single-class attacks are N/A. "
        "Treatments can retain different samples; this is not a matched-population comparison.",
        dict(
            members_globs=members_globs,
            metric=metric,
            pii_types=pii_types,
            strategies=strategies,
            signal_column=signal_column,
            num_refs=num_refs,
        ),
    )


def _pool_references(frame):
    """Pool per-reference draw summaries into one ``all`` row without discarding between-reference variance."""
    keys = [
        c
        for c in ("cohort", "model", "dataset", "strategy", "pii_type", "metric", "detection_pct")
        if c in frame
    ]
    rows = []
    for values, group in frame.groupby(keys, dropna=False, sort=False):
        valid = group.valid_draws.to_numpy(float) > 0
        counts, means = group.valid_draws.to_numpy(float)[valid], group.mean_pct.to_numpy(float)[valid]
        stds = group.std_pct.fillna(0).to_numpy(float)[valid]
        total = counts.sum()
        mean = np.average(means, weights=counts) if total else np.nan
        variance = (
            np.sum((counts - 1) * stds**2 + counts * (means - mean) ** 2) / (total - 1)
            if total > 1
            else np.nan
        )
        rows.append(
            {
                **dict(zip(keys, values)),
                "ref_idx": "all",
                "mean_pct": mean,
                "std_pct": np.sqrt(variance),
                "valid_draws": int(total),
                "total_draws": int(group.total_draws.sum()),
            }
        )
    return pd.DataFrame(rows)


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
    **options,
):
    """Detection TPR against the loss attack per reference, plus reference-pooled ``all`` rows.

    ``members_globs`` compares treatments (each pooled over its references);
    ``metrics`` adds one block per attack metric.
    """
    if panels not in {"pii_type", "reference"} or not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("panels must be pii_type/reference and error_scale nonnegative")
    data = _start(data)
    metrics = _metrics(metric, metrics)
    cohorts = _mapping(members_globs, "members_globs") if members_globs is not None else {None: members_glob}
    options = _loss_options(options)
    frames = []
    for m in metrics:
        for cohort, pattern in cohorts.items():
            summary = _merge_detection(
                data, _loss_summary(data, metric=m, by_ref=True, members_glob=pattern, **options)
            )
            if cohort is not None:
                summary.insert(0, "cohort", cohort)
            frames.append(pd.concat([summary, _pool_references(summary)], ignore_index=True))
    frame = pd.concat(frames, ignore_index=True)
    frame = _correlations(frame, [c for c in ("metric", "cohort", "pii_type", "ref_idx") if c in frame])
    return _table(
        data,
        "mia_detection_relation",
        frame,
        f"PII detection FNR (100 − TPR) (%) versus loss-attack {', '.join(metrics)} (%), joined by scrubber and PII type. "
        f"Bars are {error_scale:g}×resampling SD, not confidence intervals. "
        "Pearson r is descriptive across the displayed scrubbers within each reference/PII group; "
        "missing detection or attack measurements are omitted from the scatter and retained as N/A in the CSV. "
        "Reference 'all' pools the per-reference draws. Detection rates come from scrub.ipynb cell 5. "
        + _loss_caption(options),
        dict(
            metric=metrics[0],
            metrics=metrics,
            members_glob=members_glob,
            members_globs=members_globs,
            panels=panels,
            error_scale=error_scale,
            columns=columns,
            **options,
        ),
    )


# --- plots ------------------------------------------------------------------------------


def plot_mia_redaction(data=None, *, style=None, **options):
    table = table_mia_redaction(data, **options)
    style = style or PaperStyle(width_pt=480)
    frame = table.data
    piis, strategies = list(frame.pii_type.unique()), _order(frame.strategy)
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, len(piis), columns=table.parameters["columns"], height=2.15)
        for ax, pii in zip(axes.flat, piis):
            for i, strategy in enumerate(strategies):
                rows = frame[(frame.pii_type == pii) & (frame.strategy == strategy)].sort_values(
                    "protection_pct"
                )
                if rows.empty:
                    continue
                ax.errorbar(
                    rows.protection_pct,
                    rows.mean_pct,
                    yerr=rows.std_pct,
                    fmt=MARKERS[i % len(MARKERS)],
                    linestyle="none",
                    capsize=2,
                    markersize=style.marker_size,
                    color=style.colors.get(strategy, COLORS[i % len(COLORS)]),
                    label=_label(strategy, style),
                )
            ax.set(
                title=_label(pii, style),
                xlabel="PII protection (%)",
                ylabel=f"{table.parameters['metric']} (%)",
                ylim=(-2, 102),
                xlim=style.xlim or (-5, 103),
            )
            ax.set_xticks(sorted(frame.protection_pct.unique()))
            ax.grid(alpha=0.15)
        if style.legend:
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncol=min(4, len(labels)), frameon=False)
    return PaperPlot(fig, axes, table, style)


def _heatmap_plot(table, style, views):
    frame = table.data
    # Several backbones with identical strategy labels must remain separate.
    if frame[["model", "dataset", "strategy"]].drop_duplicates().strategy.duplicated().any():
        raise DataError("Several model/dataset identities share a strategy; narrow the CSV or pickle glob")
    strategies, piis = _order(frame.strategy), list(frame.pii_type.unique())
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, len(views), columns=len(views), height=2.8)
        for ax, (value, title, palette) in zip(axes.flat, views):
            matrix = frame.pivot(index="pii_type", columns="strategy", values=value).reindex(
                index=piis, columns=strategies
            )
            _heatmap(ax, fig, matrix, style, title, cmap=palette)
    return PaperPlot(fig, axes, table, style)


def plot_mia_scrubbers(data=None, *, style=None, **options):
    table = table_mia_scrubbers(data, **options)
    views = [("mean_pct", f"{table.parameters['metric']} (%)", "YlOrRd")]
    if table.parameters["show_detection"]:
        views.append(("detection_pct", "PII detection TPR (%)", "Blues"))
    return _heatmap_plot(table, style or PaperStyle(width_pt=480, annotate=True), views)


def plot_mia_loss_attack(data=None, *, style=None, **options):
    table = table_mia_loss_attack(data, **options)
    views = [("mean_pct", f"{table.parameters['metric']} (%)", "YlOrRd")]
    return _heatmap_plot(table, style or PaperStyle(width_pt=480, annotate=True), views)


def _comparison_plot(table, style):
    style = style or PaperStyle(width_pt=480, annotate=True)
    frame = table.data
    cohorts = list(frame.cohort.unique())
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, len(cohorts), columns=2, height=3)
        for ax, cohort in zip(axes.flat, cohorts):
            matrix = (
                frame[frame.cohort == cohort]
                .pivot(index="pii_type", columns="strategy", values="mean_pct")
                .reindex(index=frame.pii_type.unique(), columns=_order(frame.strategy))
            )
            _heatmap(ax, fig, matrix, style, f"{_label(cohort, style)}\n{table.parameters['metric']} (%)")
    return PaperPlot(fig, axes, table, style)


def plot_mia_rmia_comparison(data=None, *, style=None, **options):
    return _comparison_plot(table_mia_rmia_comparison(data, **options), style)


def plot_mia_loss_comparison(data=None, *, style=None, **options):
    return _comparison_plot(table_mia_loss_comparison(data, **options), style)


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
    """Detection FNR (x) against MIA (y) in a grid of ``rows`` × ``cols`` panels.

    A single row wraps its panels into ``columns``. Panels of the same metric
    share y-limits, which are set explicitly, so grids never share axes.
    """
    error_scale = table.parameters["error_scale"]
    row_values = list(frame[rows].dropna().unique()) if rows else [None]
    col_values = list(frame[cols].dropna().unique())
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
                for i, key in enumerate(series_values):
                    points = panel[panel[series] == key].dropna(subset=["mean_pct", "detection_pct"])
                    if points.empty:
                        continue
                    label = series_label(key, points)
                    artist = ax.errorbar(
                        100 - points.detection_pct,
                        points.mean_pct,
                        yerr=error_scale * points.std_pct,
                        fmt=MARKERS[i % len(MARKERS)],
                        linestyle="none",
                        capsize=2,
                        markersize=style.marker_size,
                        color=style.colors.get(str(key), COLORS[(i + 1) % len(COLORS)]),
                        label=label,
                    )
                    legend.setdefault(label, artist)
                    if style.annotate:
                        for point in points.itertuples():
                            ax.annotate(
                                _label(point.strategy, style),
                                (100 - point.detection_pct, point.mean_pct),
                                fontsize=style.font_size - 2,
                            )
                ax.set(
                    title=col_label(col) if row is None or index < ncols else "",
                    xlabel="PII Removal FNR (%)" if index >= count - ncols else "",
                    ylabel=row_label(row) if ylabel_all or index % ncols == 0 else "",
                    xlim=style.xlim or (-3, 103),
                )
                ax.grid(alpha=0.15)
        for metric in frame.metric.unique():
            selected = [(ax, panel) for ax, panel in panels if (panel.metric == metric).all()]
            limits = style.ylim or ylim
            if limits is None:
                shown = pd.concat([panel for _, panel in selected]).dropna(
                    subset=["mean_pct", "detection_pct"]
                )
                error = error_scale * shown.std_pct.fillna(0)
                low, high = float((shown.mean_pct - error).min()), float((shown.mean_pct + error).max())
                padding = max(0.5, 0.08 * (high - low))
                limits = (max(0, low - padding), min(100, high + padding))
            for ax, _ in selected:
                ax.set_ylim(limits)
        _series_legend(fig, legend, style, heading=heading)
    return PaperPlot(fig, axes, table, style)


def plot_mia_detection_relation(data=None, *, style=None, **options):
    table = table_mia_detection_relation(data, **options)
    style = style or PaperStyle(width_pt=480)
    frame, parameters = table.data, table.parameters
    multi = len(parameters["metrics"]) > 1

    def metric_label(value):
        # Single-metric layouts have no metric row; label them with the one metric.
        return f"{parameters['metrics'][0] if value is None else value} (%)"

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
                rows="cohort", cols="metric", row_label=lambda c: f"{_label(c, style)} (%)", col_label=str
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
    if len(metrics) > 1:
        layout = dict(
            rows="cohort", cols="metric", row_label=lambda c: f"{_label(c, style)} (%)", col_label=str
        )
    else:
        layout = dict(
            rows=None,
            cols="cohort",
            row_label=lambda _: f"RMIA {metrics[0]} (%)",
            col_label=lambda c: _label(c, style),
            ylim=(-3, 103),
            ylabel_all=not style.sharey,
        )
    return _relation_plot(
        table,
        style,
        table.data,
        series="pii_type",
        columns=None,
        series_label=lambda key, _: _label(key, style),
        heading="PII Type:",
        **layout,
    )


# --- loss distributions and differences (new_mias.ipynb) --------------------------------------


def gaussian_density(values, *, grid_size=200, bandwidth_adjust=1.0, cut=3.0):
    """Univariate Gaussian KDE with Scott bandwidth, as in seaborn's defaults."""
    if (
        int(grid_size) != grid_size
        or grid_size < 2
        or not np.isfinite([bandwidth_adjust, cut]).all()
        or bandwidth_adjust <= 0
        or cut < 0
    ):
        raise ValueError("KDE needs grid_size >= 2, positive bandwidth_adjust, and nonnegative cut")
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or np.ptp(values) == 0:
        return np.array([]), np.array([]), np.nan
    bandwidth = values.std(ddof=1) * len(values) ** (-1 / 5) * bandwidth_adjust
    points = np.linspace(values.min() - cut * bandwidth, values.max() + cut * bandwidth, int(grid_size))
    density = np.zeros(len(points))
    for start in range(0, len(values), 2048):
        z = (points[:, None] - values[None, start : start + 2048]) / bandwidth
        density += np.exp(-0.5 * z**2).sum(axis=1)
    density /= len(values) * bandwidth * np.sqrt(2 * np.pi)
    return points, density, bandwidth


def _cohorts(data, cohorts, *, signal_column, pii_types):
    frames = [
        data.prepared(files, signal_column=signal_column).assign(cohort=label)
        for label, files in _mapping(cohorts, "cohorts").items()
    ]
    return _select(pd.concat(frames, ignore_index=True), pii_types=pii_types, strategies="all")


def _distribution_table(
    name,
    data,
    *,
    cohorts,
    value,
    pii_types="all",
    signal_column="pii_losses",
    ref_idx=0,
    metric="TPR@5%FPR",
    grid_size=200,
    bandwidth_adjust=1.0,
    cut=3.0,
    columns=2,
):
    if value not in LOSS_LABELS or metric not in METRICS or int(ref_idx) != ref_idx or ref_idx < 0:
        raise ValueError("Select a supported loss statistic, MIA metric and nonnegative reference index")
    data = _start(data)
    frame = _cohorts(data, cohorts, signal_column=signal_column, pii_types=pii_types)
    results, curves = [], []
    for cohort in cohorts:
        for pii in frame.pii_type.unique():
            group = frame[(frame.cohort == cohort) & (frame.pii_type == pii)]
            attack = np.nan
            if value == "reference":
                if any(len(a) <= ref_idx for a in group.loss):
                    raise DataError(f"Reference {ref_idx} is unavailable for {cohort}/{pii}")
                losses = np.array([a[int(ref_idx)] for a in group.loss])
                members = np.array([a[int(ref_idx)] == -1 for a in group.in_out], dtype=bool)
                attack = attack_metrics(-losses, members)[metric]
                parts = [("Members", losses[members]), ("Non-members", losses[~members])]
            else:
                parts = [("All", group[value].to_numpy(float))]
            for membership, values in parts:
                valid = values[np.isfinite(values)]
                points, density, bandwidth = gaussian_density(
                    valid, grid_size=grid_size, bandwidth_adjust=bandwidth_adjust, cut=cut
                )
                keys = dict(cohort=cohort, pii_type=pii, membership=membership)
                results.append(
                    {
                        **keys,
                        "samples": len(valid),
                        "total_samples": len(values),
                        "mean": valid.mean() if len(valid) else np.nan,
                        "std": valid.std(ddof=1) if len(valid) > 1 else np.nan,
                        "bandwidth": bandwidth,
                        "attack_pct": attack,
                    }
                )
                curves.extend({**keys, "loss": x, "density": y} for x, y in zip(points, density))
    columns_display = [
        ("cohort", "Cohort"),
        ("pii_type", "PII type"),
        ("membership", "Membership"),
        ("samples", "Samples"),
        ("mean", "Mean loss"),
        ("std", "SD"),
    ]
    if value == "reference":
        columns_display.append(("attack_pct", "MIA %"))
    caption = f"{LOSS_LABELS[value]} distributions from the explicitly listed prepared files. "
    if value == "out_token_mean":
        caption += "Each sample averages tokens and out-reference models together, matching new_mias.ipynb cell 3; tokens are not summed. "
    elif value == "reference":
        caption += f"Reference {ref_idx}; in_out=-1 denotes members. Titles report full-cohort negative-loss {metric} (%), with interpolated ROC TPR. "
    else:
        caption += "Tokens are summed before reducing across references; in_out=-1 is in, +1 is out. "
    caption += (
        "Gaussian KDE uses Scott bandwidth times bandwidth_adjust on each cohort independently. "
        "Empty groups are N/A; constant or singleton groups show a vertical marker, without a KDE. Summary SD is across samples."
    )
    return _table(
        data,
        name,
        results,
        caption,
        dict(
            cohorts=cohorts,
            value=value,
            pii_types=pii_types,
            signal_column=signal_column,
            ref_idx=ref_idx,
            metric=metric,
            grid_size=grid_size,
            bandwidth_adjust=bandwidth_adjust,
            cut=cut,
            columns=columns,
        ),
        columns_display,
        extra={
            ".density.csv": pd.DataFrame(
                curves, columns=["cohort", "pii_type", "membership", "loss", "density"]
            )
        },
    )


def table_mia_language_losses(data=None, *, cohorts=None, value="out_token_mean", pii_types=None, **options):
    return _distribution_table(
        "mia_language_losses",
        data,
        cohorts=cohorts if cohorts is not None else LANGUAGE_COHORTS,
        value=value,
        pii_types=pii_types if pii_types is not None else ["birthdate", *PII_TYPES],
        **options,
    )


def table_mia_scrubber_losses(data=None, *, cohorts=None, value="L_in", **options):
    return _distribution_table(
        "mia_scrubber_losses",
        data,
        cohorts=cohorts if cohorts is not None else SCRUBBER_COHORTS,
        value=value,
        **options,
    )


def table_mia_membership_losses(data=None, *, cohorts=None, **options):
    return _distribution_table(
        "mia_membership_losses",
        data,
        cohorts=cohorts if cohorts is not None else SCRUBBER_COHORTS,
        value="reference",
        **options,
    )


def _distribution_plot(table, style):
    style = style or PaperStyle(width_pt=480)
    frame, curves, parameters = table.data, table.extra[".density.csv"], table.parameters
    series = list(frame[["cohort", "membership"]].drop_duplicates().itertuples(index=False, name=None))
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, frame.pii_type.nunique(), columns=parameters["columns"], height=2.1)
        legend = {}
        for ax, (pii, group) in zip(axes.flat, frame.groupby("pii_type", sort=False)):
            for i, (cohort, membership) in enumerate(series):
                selected = curves[
                    (curves.pii_type == pii) & (curves.cohort == cohort) & (curves.membership == membership)
                ]
                stats = group[(group.cohort == cohort) & (group.membership == membership)].iloc[0]
                label = _label(cohort, style) + (f" · {membership}" if membership != "All" else "")
                color = style.colors.get(label, style.colors.get(cohort, COLORS[(i + 1) % len(COLORS)]))
                if not selected.empty:
                    (artist,) = ax.plot(
                        selected.loss, selected.density, label=label, color=color, linewidth=style.linewidth
                    )
                    legend.setdefault(label, artist)
                elif stats.samples:
                    artist = ax.axvline(
                        stats["mean"],
                        label=label + " (constant)",
                        color=color,
                        linestyle=":",
                        linewidth=style.linewidth,
                    )
                    legend.setdefault(label + " (constant)", artist)
            title = _label(pii, style)
            xlabel = LOSS_LABELS[parameters["value"]]
            if parameters["value"] == "reference":
                attacks = group.drop_duplicates("cohort")
                title += f"\n{parameters['metric']}: " + "; ".join(
                    f"{_label(r.cohort, style)} {r.attack_pct:.1f}%"
                    if np.isfinite(r.attack_pct)
                    else f"{_label(r.cohort, style)}: N/A"
                    for r in attacks.itertuples()
                )
                xlabel += f" (reference {parameters['ref_idx']})"
            ax.set(title=title, xlabel=xlabel, ylabel="Density", ylim=(0, None))
            if style.xlim:
                ax.set_xlim(style.xlim)
            ax.grid(alpha=0.15)
            if group.samples.sum() == 0:
                ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center")
        _series_legend(fig, legend, style)
    return PaperPlot(fig, axes, table, style)


def plot_mia_language_losses(data=None, *, style=None, **options):
    return _distribution_plot(table_mia_language_losses(data, **options), style)


def plot_mia_scrubber_losses(data=None, *, style=None, **options):
    return _distribution_plot(table_mia_scrubber_losses(data, **options), style)


def plot_mia_membership_losses(data=None, *, style=None, **options):
    return _distribution_plot(table_mia_membership_losses(data, **options), style)


def table_mia_loss_differences(
    data=None,
    *,
    cohorts=None,
    comparisons=None,
    pii_types="all",
    signal_column="pii_losses",
    matched=True,
    lr_reduction="sum",
    lr_direction="after_minus_before",
):
    if lr_reduction not in {"mean", "sum"} or lr_direction not in {
        "after_minus_before",
        "before_minus_after",
    }:
        raise ValueError(
            "lr_reduction must be mean/sum and lr_direction after_minus_before/before_minus_after"
        )
    data = _start(data)
    cohorts = cohorts if cohorts is not None else REDACTION_COHORTS
    comparisons = _mapping(
        comparisons
        if comparisons is not None
        else {"0% → 50%": ["0%", "50%"], "50% → 95%": ["50%", "95%"], "0% → 95%": ["0%", "95%"]},
        "comparisons",
    )
    frame = _cohorts(data, cohorts, signal_column=signal_column, pii_types=pii_types)
    keys = ["sample_id", "pii_type"]
    if matched:
        if frame.sample_id.isna().any():
            raise DataError("Matched comparisons require user_id or original_idx in every prepared input")
        if frame.duplicated(["cohort", *keys]).any():
            raise DataError("Duplicate sample identities within a matched cohort")
    results = []
    for label, pair in comparisons.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(v not in cohorts for v in pair):
            raise ValueError(f"Comparison {label!r} must name two configured cohorts")
        before, after = [frame[frame.cohort == value] for value in pair]
        joined = None
        if matched:
            joined = before.merge(after, on=keys, suffixes=("_before", "_after"), validate="one_to_one")
            if any(not np.array_equal(a, b) for a, b in zip(joined.in_out_before, joined.in_out_after)):
                raise DataError(f"Reference membership/order differs between matched samples in {label}")
        for pii in frame.pii_type.unique():
            left, right = before[before.pii_type == pii], after[after.pii_type == pii]
            for statistic, column in (("L_in", "L_in"), ("L_out", "L_out"), ("LR", f"LR_{lr_reduction}")):
                sign = -1 if statistic == "LR" and lr_direction == "after_minus_before" else 1
                if matched:
                    group = joined[joined.pii_type == pii]
                    delta = sign * (group[f"{column}_before"] - group[f"{column}_after"])
                    mean, std, samples = delta.mean(), delta.std(), int(delta.count())
                    before_mean, after_mean = (
                        group[f"{column}_before"].mean(),
                        group[f"{column}_after"].mean(),
                    )
                else:
                    before_mean, after_mean = left[column].mean(), right[column].mean()
                    mean, std, samples = sign * (before_mean - after_mean), np.nan, np.nan
                results.append(
                    dict(
                        comparison=label,
                        pii_type=pii,
                        statistic=statistic,
                        mean=mean,
                        std=std,
                        matched_samples=samples,
                        before_samples=len(left),
                        after_samples=len(right),
                        before_mean=before_mean,
                        after_mean=after_mean,
                    )
                )
    return _table(
        data,
        "mia_loss_differences",
        results,
        "Loss changes between explicitly ordered cohorts. L_in and L_out: before minus after; "
        f"LR: {lr_direction.replace('_', ' ')}. Tokens are summed; L_in/L_out average references by membership, "
        f"and LR is the {lr_reduction} of loss × in_out over references. "
        + (
            "Matched by stored sample ID and PII type with identical reference membership masks; mean and SD of per-sample differences on the intersection. "
            if matched
            else "Unmatched differences of cohort means; SD and matched sample count are not defined. "
        )
        + "Missing comparisons remain N/A. This follows the distinct reductions in new_mias.ipynb cells 21, 36 and 41.",
        dict(
            cohorts=cohorts,
            comparisons=comparisons,
            pii_types=pii_types,
            signal_column=signal_column,
            matched=matched,
            lr_reduction=lr_reduction,
            lr_direction=lr_direction,
        ),
        [
            ("comparison", "Comparison"),
            ("pii_type", "PII type"),
            ("statistic", "Statistic"),
            ("mean", "Mean change"),
            ("std", "SD"),
            ("matched_samples", "Matched samples"),
        ],
    )


def plot_mia_loss_differences(data=None, *, style=None, **options):
    table = table_mia_loss_differences(data, **options)
    style = style or PaperStyle(width_pt=480, annotate=True)
    frame = table.data
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, 3, columns=3, height=2.8)
        for ax, (statistic, group) in zip(axes.flat, frame.groupby("statistic", sort=False)):
            matrix = group.pivot(index="pii_type", columns="comparison", values="mean").reindex(
                index=frame.pii_type.unique(), columns=frame.comparison.unique()
            )
            direction = (
                table.parameters["lr_direction"].replace("_", " ")
                if statistic == "LR"
                else "before minus after"
            )
            _heatmap(ax, fig, matrix, style, f"{statistic}\n{direction}", signed=True)
    return PaperPlot(fig, axes, table, style)


NAMES = (
    "mia_redaction",
    "mia_scrubbers",
    "mia_loss_attack",
    "mia_detection_relation",
    "mia_rmia_comparison",
    "mia_rmia_detection_relation",
    "mia_loss_comparison",
    "mia_language_losses",
    "mia_scrubber_losses",
    "mia_membership_losses",
    "mia_loss_differences",
)
# A second recipe configuration of the same visual, rendered under its own output name.
ALIASES = {
    "mia_detection_by_reference": "mia_detection_relation",
    "mia_rmia_detection_relation_by_metric": "mia_rmia_detection_relation",
}
PLOTS = {name: globals()[f"plot_{name}"] for name in NAMES}
TABLES = {name: globals()[f"table_{name}"] for name in NAMES}
for _alias, _target in ALIASES.items():
    PLOTS[_alias], TABLES[_alias] = PLOTS[_target], TABLES[_target]
