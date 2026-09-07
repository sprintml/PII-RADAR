"""Prepared-data comparisons from new_mias.ipynb (cells 2–41).

The notebook's later generation/utility experiments use different inputs and
are independent of these reference-loss and RMIA views.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from .data import DataError
from .mia import (
    COLORS,
    MARKERS,
    MEMBERS,
    PRIVASIS_CSV,
    MIATable,
    _figure,
    _label,
    _order,
    _select,
    _start,
    _summary,
    table_mia_scrubbers,
)
from .mia_data import METRICS, attack_metrics
from .paper import PaperPlot, PaperStyle, _rc
from .style import paper_style

RANDOM_CSV = "privasis_random/reference_pii_losses/privasis_rmia_4refs_raw.csv"
RANDOM_MEMBERS = "privasis_random/reference_pii_losses/*/*_members.pkl"
PII_TYPES = ["credit_card|number", "email", "phone_number", "public_ipv4"]


def _pair(root, model, dataset):
    return [
        f"{root}/reference_pii_losses/{model}/{dataset.format(part=part)}.pkl"
        for part in ("members", "non_members")
    ]


SCRUBBER_COHORTS = {
    "Scrubbed": _pair("privasis", "olmo_privasis_openpipe", "privasis_openpipe_{part}"),
    "Random": _pair(
        "privasis_random",
        "olmo_privasis_random_openpipe",
        "privasis_random_openpipe_{part}",
    ),
}
LANGUAGE_COHORTS = {
    label: f"onion_w_benign/reference_pii_losses/smol_text_pretrain/{stem}_members.pkl"
    for label, stem in (
        ("P4Ms", "onion_text_pretrain"),
        ("DE", "onion_de"),
        ("JA", "onion_jap"),
    )
}
REDACTION_COHORTS = {
    "0%": _pair("onion_w_benign", "smol_text_pretrain", "onion_text_pretrain_{part}"),
    "50%": _pair(
        "onion_w_benign",
        "smol_text_pretrain_half",
        "onion_text_pretrain_{part}_half_w_pii",
    ),
    "95%": _pair(
        "onion_w_benign", "smol_text_pretrain_95", "onion_text_pretrain_{part}_95_w_pii"
    ),
}


def _mapping(values, name):
    if (
        not isinstance(values, dict)
        or not values
        or any(not isinstance(k, str) or not k for k in values)
    ):
        raise ValueError(f"{name} must map nonempty labels to inputs")
    return values


def _table(name, data, frame, caption, parameters, columns):
    return MIATable(
        name,
        frame,
        caption,
        {**parameters, "display_columns": columns},
        dict(data.used),
        str(data.root),
    )


def _comparison_grid(frame, *, pii_types, strategies):
    identities = frame[["cohort", "strategy", "model", "dataset"]].drop_duplicates()
    if identities.duplicated(["cohort", "strategy"]).any():
        raise DataError("Several model/dataset identities share a comparison strategy")
    grid = pd.MultiIndex.from_product(
        [frame.cohort.unique(), frame.strategy.unique(), frame.pii_type.unique()],
        names=["cohort", "strategy", "pii_type"],
    ).to_frame(index=False)
    result = grid.merge(
        frame, how="left", on=["cohort", "strategy", "pii_type"], validate="one_to_one"
    )
    result = _select(result, pii_types=pii_types, strategies=strategies)
    result[["valid_draws", "total_draws"]] = (
        result[["valid_draws", "total_draws"]].fillna(0).astype(int)
    )
    return result


COMPARISON_COLUMNS = [
    ("cohort", "Treatment"),
    ("strategy", "Strategy"),
    ("pii_type", "PII type"),
    ("mean_pct", "MIA %"),
    ("std_pct", "SD (pp)"),
    ("valid_draws", "Draws"),
]


def table_mia_rmia_comparison(
    data=None,
    *,
    csvs=None,
    metric="TPR@5%FPR",
    pii_types="all",
    strategies="all",
    pair_pooling=False,
):
    data = _start(data)
    csvs = _mapping(
        csvs
        if csvs is not None
        else {"Scrubbers": PRIVASIS_CSV, "Random replacement": RANDOM_CSV},
        "csvs",
    )
    frames, sources = [], {}
    for label, csv in csvs.items():
        table = table_mia_scrubbers(
            data,
            csv=csv,
            metric=metric,
            pair_pooling=pair_pooling,
            show_detection=False,
        )
        frames.append(table.data.assign(cohort=label))
        sources.update(table.sources)
    data.used = sources
    frame = _comparison_grid(
        pd.concat(frames, ignore_index=True), pii_types=pii_types, strategies=strategies
    )
    return _table(
        "mia_rmia_comparison",
        data,
        frame,
        f"RMIA {metric} (%) for each treatment, averaged over {'paired ' if pair_pooling else ''}reference/resampling draws. "
        "Panels share a 0–100% scale. Missing treatment/strategy/PII measurements remain N/A. "
        "Strategy names are retained from each producer; privasis_cleaner is not assumed to be privasis. "
        "The recipe declares the metric for CSVs that omit its name; SD is descriptive, not a confidence interval.",
        dict(
            csvs=csvs,
            metric=metric,
            pii_types=pii_types,
            strategies=strategies,
            pair_pooling=pair_pooling,
        ),
        COMPARISON_COLUMNS,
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
        members_globs
        if members_globs is not None
        else {"Scrubbers": MEMBERS, "Random replacement": RANDOM_MEMBERS},
        "members_globs",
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
        frame = _summary(
            trials.assign(score=trials[metric]),
            ["model", "dataset", "strategy", "pii_type"],
            metric=metric,
        )
        frames.append(frame.assign(cohort=label))
    frame = _comparison_grid(
        pd.concat(frames, ignore_index=True), pii_types=pii_types, strategies=strategies
    )
    return _table(
        "mia_loss_comparison",
        data,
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
        COMPARISON_COLUMNS,
    )


def _matrix(ax, fig, matrix, style, title, *, signed=False):
    values = matrix.to_numpy(float)
    limit = max(
        float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 0, 1e-12
    )
    cmap = plt.get_cmap("RdBu_r" if signed else "YlOrRd").with_extremes(bad="#E7E8E9")
    artist = ax.imshow(
        values,
        aspect="auto",
        cmap=cmap,
        vmin=-limit if signed else 0,
        vmax=limit if signed else 100,
    )
    ax.set_xticks(
        range(len(matrix.columns)),
        [_label(v, style) for v in matrix.columns],
        rotation=45,
        ha="right",
    )
    ax.set_yticks(range(len(matrix.index)), [_label(v, style) for v in matrix.index])
    ax.set_title(title)
    for (row, col), value in np.ndenumerate(values):
        if style.annotate or not np.isfinite(value):
            dark = abs(value) > 0.65 * limit if signed else value > 65
            ax.text(
                col,
                row,
                f"{value:.2f}"
                if signed and np.isfinite(value)
                else f"{value:.1f}"
                if np.isfinite(value)
                else "N/A",
                ha="center",
                va="center",
                fontsize=style.font_size - 1,
                color="white" if dark else "#17252D",
            )
    fig.colorbar(artist, ax=ax, shrink=0.75, pad=0.02)


def _comparison_plot(table, style):
    style = style or PaperStyle(width_pt=480, annotate=True)
    frame = table.data
    cohorts = list(frame.cohort.unique())
    with paper_style(style.dpi), _rc(style):
        fig, axes = _figure(style, len(cohorts), 2, 3)
        for ax, cohort in zip(axes.flat, cohorts):
            matrix = frame[frame.cohort == cohort].pivot(
                index="pii_type", columns="strategy", values="mean_pct"
            )
            matrix = matrix.reindex(
                index=frame.pii_type.unique(), columns=_order(frame.strategy)
            )
            _matrix(
                ax,
                fig,
                matrix,
                style,
                f"{_label(cohort, style)}\n{table.parameters['metric']} (%)",
            )
    return PaperPlot(fig, axes, table, style)


def plot_mia_rmia_comparison(data=None, *, style=None, **options):
    return _comparison_plot(table_mia_rmia_comparison(data, **options), style)


def plot_mia_loss_comparison(data=None, *, style=None, **options):
    return _comparison_plot(table_mia_loss_comparison(data, **options), style)


def table_mia_rmia_detection_relation_by_metric(
    data=None, *, error_scale=1.96, metrics=None, **options
):
    if not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("error_scale must be finite and nonnegative")
    data = _start(data)
    selected_metrics = list(metrics or [options.pop("metric", "TPR@5%FPR")])
    if not selected_metrics or len(set(selected_metrics)) != len(selected_metrics):
        raise ValueError("metrics must be a nonempty list without duplicates")
    if len(selected_metrics) > 1:
        csvs = _mapping(options.get("csvs"), "csvs")
        for csv in csvs.values():
            raw = data._read(
                csv, lambda payload: pd.read_csv(io.BytesIO(payload)), kind="csv"
            )
            has_long_metrics = "metric" in raw and set(selected_metrics) <= set(
                raw.metric.dropna()
            )
            has_wide_metrics = set(selected_metrics) <= set(raw.columns)
            if not has_long_metrics and not has_wide_metrics:
                raise DataError(
                    f"Multi-metric relation requires either a metric column or "
                    f"columns {selected_metrics} in {csv}; found {list(raw.columns)}"
                )
    tables, sources = [], {}
    for metric in selected_metrics:
        current = table_mia_rmia_comparison(data, metric=metric, **options)
        tables.append(current)
        sources.update(current.sources)
    table = tables[0]
    frame = pd.concat([item.data for item in tables], ignore_index=True).merge(
        data.detection(),
        on=["strategy", "pii_type"],
        how="left",
        validate="many_to_one",
    )
    frame["pearson_r"], frame["correlation_points"] = np.nan, 0
    for _, group in frame.groupby(["metric", "cohort"], sort=False):
        valid = group[["mean_pct", "detection_pct"]].dropna()
        if len(valid) >= 2 and (valid.std() > 0).all():
            frame.loc[group.index, "pearson_r"] = np.corrcoef(
                valid.mean_pct, valid.detection_pct
            )[0, 1]
        frame.loc[group.index, "correlation_points"] = len(valid)
    return _table(
        "mia_rmia_detection_relation_by_metric",
        data,
        frame,
        f"PII Removal FNR versus RMIA for {', '.join(selected_metrics)}, joined by strategy and PII type. Bars are {error_scale:g}×SD, "
        "not confidence intervals. Pearson r pools available strategy/PII points within each treatment. "
        "Both treatments use the scrubber's measured detection TPR from scrub.ipynb cell 5; "
        "this is not a measured removal rate for random replacement.",
        {**table.parameters, "metrics": selected_metrics, "error_scale": error_scale},
        COMPARISON_COLUMNS + [("detection_pct", "Detection TPR %")],
    )


def plot_mia_rmia_detection_relation_by_metric(data=None, *, style=None, **options):
    table = table_mia_rmia_detection_relation_by_metric(data, **options)
    style = style or PaperStyle(width_pt=480)
    frame = table.data
    with paper_style(style.dpi), _rc(style):
        metrics = table.parameters["metrics"]
        cohorts = list(frame.cohort.unique())
        fig, axes = _figure(
            replace(style, sharey=False),
            len(metrics) * len(cohorts),
            len(cohorts),
            2.4 * len(metrics),
        )
        for row_idx, metric in enumerate(metrics):
          row_axes = []
          for col_idx, cohort in enumerate(cohorts):
            ax = axes[row_idx, col_idx] if len(metrics) > 1 else axes.flat[col_idx]
            row_axes.append(ax)
            group = frame[(frame.metric == metric) & (frame.cohort == cohort)]
            for i, pii in enumerate(frame.pii_type.unique()):
                rows = group[group.pii_type == pii].dropna(
                    subset=["mean_pct", "detection_pct"]
                )
                if rows.empty:
                    continue
                ax.errorbar(
                    rows.detection_pct,
                    rows.mean_pct,
                    yerr=rows.std_pct * table.parameters["error_scale"],
                    fmt=MARKERS[i % len(MARKERS)],
                    linestyle="none",
                    capsize=2,
                    color=style.colors.get(pii, COLORS[(i + 1) % len(COLORS)]),
                    markersize=style.marker_size,
                    label=_label(pii, style),
                )
            r, n = group.pearson_r.iloc[0], group.correlation_points.iloc[0]
            cohort_label = (
                "Random" if cohort == "Random replacement" else _label(cohort, style)
            )
            title = (
                f"{cohort_label}"
                if np.isfinite(r)
                else f"{cohort_label} (r=N/A, n={n})"
            )
            ax.set(
                title=title if row_idx == 0 else "",
                xlabel="PII Removal FNR (%)" if row_idx == len(metrics) - 1 else "",
                ylabel=(
                    f"{metric} (%)"
                    if not style.sharey or col_idx == 0
                    else ""
                ),
                xlim=style.xlim or (-3, 103),
                ylim=style.ylim,
            )
            ax.grid(alpha=0.15)
            ax.invert_xaxis()
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda value, _position: f"{100 - value:g}")
            )
          if style.ylim is None:
            metric_rows = frame[frame.metric == metric]
            error = metric_rows.std_pct.fillna(0) * table.parameters["error_scale"]
            low = float((metric_rows.mean_pct - error).min())
            high = float((metric_rows.mean_pct + error).max())
            margin = max((high - low) * 0.08, 1.0)
            for ax in row_axes:
                ax.set_ylim(low - margin, high + margin)
        _legend(fig, axes, style)
    return PaperPlot(fig, axes, table, style)


def table_mia_rmia_detection_relation(data=None, *, error_scale=1.96, **options):
    if not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("error_scale must be finite and nonnegative")
    data = _start(data)
    table = table_mia_rmia_comparison(data, **options)
    frame = table.data.merge(
        data.detection(),
        on=["strategy", "pii_type"],
        how="left",
        validate="many_to_one",
    )
    frame["pearson_r"], frame["correlation_points"] = np.nan, 0
    for _, group in frame.groupby("cohort", sort=False):
        valid = group[["mean_pct", "detection_pct"]].dropna()
        if len(valid) >= 2 and (valid.std() > 0).all():
            frame.loc[group.index, "pearson_r"] = np.corrcoef(
                valid.mean_pct, valid.detection_pct
            )[0, 1]
        frame.loc[group.index, "correlation_points"] = len(valid)
    return _table(
        "mia_rmia_detection_relation",
        data,
        frame,
        table.caption
        + f" PII Removal FNR versus RMIA. Bars are {error_scale:g}×SD, not confidence intervals.",
        {**table.parameters, "error_scale": error_scale},
        COMPARISON_COLUMNS + [("detection_pct", "Detection TPR %")],
    )


def plot_mia_rmia_detection_relation(data=None, *, style=None, **options):
    table = table_mia_rmia_detection_relation(data, **options)
    style = style or PaperStyle(width_pt=480)
    frame = table.data
    with paper_style(style.dpi), _rc(style):
        cohorts = list(frame.cohort.unique())
        fig, axes = _figure(style, len(cohorts), len(cohorts), 2.8)
        for col_idx, cohort in enumerate(cohorts):
            ax = axes.flat[col_idx]
            group = frame[frame.cohort == cohort]
            for i, pii in enumerate(frame.pii_type.unique()):
                rows = group[group.pii_type == pii].dropna(subset=["mean_pct", "detection_pct"])
                if rows.empty:
                    continue
                ax.errorbar(
                    rows.detection_pct,
                    rows.mean_pct,
                    yerr=rows.std_pct * table.parameters["error_scale"],
                    fmt=MARKERS[i % len(MARKERS)],
                    linestyle="none",
                    capsize=2,
                    color=style.colors.get(pii, COLORS[(i + 1) % len(COLORS)]),
                    markersize=style.marker_size,
                    label=_label(pii, style),
                )
            cohort_label = "Random" if cohort == "Random replacement" else _label(cohort, style)
            ax.set(
                title=cohort_label,
                xlabel="PII Removal FNR (%)",
                ylabel=f"RMIA {table.parameters['metric']} (%)" if not style.sharey or col_idx == 0 else "",
                xlim=style.xlim or (-3, 103),
                ylim=style.ylim or (-3, 103),
            )
            ax.grid(alpha=0.15)
            ax.invert_xaxis()
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda value, _position: f"{100 - value:g}")
            )
        _legend(fig, axes, style)
    return PaperPlot(fig, axes, table, style)


def _cohorts(data, cohorts, *, signal_column, pii_types):
    frames = [
        data.prepared(files, signal_column=signal_column).assign(cohort=label)
        for label, files in _mapping(cohorts, "cohorts").items()
    ]
    return _select(
        pd.concat(frames, ignore_index=True), pii_types=pii_types, strategies="all"
    )


def gaussian_density(values, *, grid_size=200, bandwidth_adjust=1.0, cut=3.0):
    """Univariate Gaussian KDE with Scott bandwidth, as in seaborn's defaults."""
    if (
        int(grid_size) != grid_size
        or grid_size < 2
        or not np.isfinite([bandwidth_adjust, cut]).all()
        or bandwidth_adjust <= 0
        or cut < 0
    ):
        raise ValueError(
            "KDE needs grid_size >= 2, positive bandwidth_adjust, and nonnegative cut"
        )
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or np.ptp(values) == 0:
        return np.array([]), np.array([]), np.nan
    bandwidth = values.std(ddof=1) * len(values) ** (-1 / 5) * bandwidth_adjust
    grid = np.linspace(
        values.min() - cut * bandwidth, values.max() + cut * bandwidth, int(grid_size)
    )
    density = np.zeros(len(grid))
    for start in range(0, len(values), 2048):
        z = (grid[:, None] - values[None, start : start + 2048]) / bandwidth
        density += np.exp(-0.5 * z**2).sum(axis=1)
    density /= len(values) * bandwidth * np.sqrt(2 * np.pi)
    return grid, density, bandwidth


@dataclass
class DistributionTable(MIATable):
    density_data: pd.DataFrame

    def _sidecars(self, stem, kind, paths, settings):
        curves = stem.with_suffix(".density.csv")
        curves.write_text(self.density_data.to_csv(index=False, float_format="%.17g"))
        super()._sidecars(stem, kind, [*paths, curves], settings)


LOSS_LABELS = {
    "out_token_mean": "Mean token loss (out references)",
    "L_in": "Summed loss (mean over in references)",
    "L_out": "Summed loss (mean over out references)",
    "LR_mean": "Mean signed reference loss",
    "LR_sum": "Sum of signed reference losses",
    "reference": "Summed token loss",
}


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
    if (
        value not in LOSS_LABELS
        or metric not in METRICS
        or int(ref_idx) != ref_idx
        or ref_idx < 0
    ):
        raise ValueError(
            "Select a supported loss statistic, MIA metric and nonnegative reference index"
        )
    data = _start(data)
    frame = _cohorts(data, cohorts, signal_column=signal_column, pii_types=pii_types)
    results, curves = [], []
    for cohort in cohorts:
        for pii in frame.pii_type.unique():
            group = frame[(frame.cohort == cohort) & (frame.pii_type == pii)]
            attack = np.nan
            if value == "reference":
                if any(len(a) <= ref_idx for a in group.loss):
                    raise DataError(
                        f"Reference {ref_idx} is unavailable for {cohort}/{pii}"
                    )
                losses = np.array([a[int(ref_idx)] for a in group.loss])
                members = np.array(
                    [a[int(ref_idx)] == -1 for a in group.in_out], dtype=bool
                )
                attack = attack_metrics(-losses, members)[metric]
                parts = [
                    ("Members", losses[members]),
                    ("Non-members", losses[~members]),
                ]
            else:
                parts = [("All", group[value].to_numpy(float))]
            for membership, values in parts:
                valid = values[np.isfinite(values)]
                grid, density, bandwidth = gaussian_density(
                    valid,
                    grid_size=grid_size,
                    bandwidth_adjust=bandwidth_adjust,
                    cut=cut,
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
                curves.extend(
                    {**keys, "loss": x, "density": y} for x, y in zip(grid, density)
                )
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
    caption += "Gaussian KDE uses Scott bandwidth times bandwidth_adjust on each cohort independently. "
    caption += "Empty groups are N/A; constant or singleton groups show a vertical marker, without a KDE. Summary SD is across samples."
    parameters = dict(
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
        display_columns=columns_display,
    )
    return DistributionTable(
        name,
        pd.DataFrame(results),
        caption,
        parameters,
        dict(data.used),
        str(data.root),
        pd.DataFrame(
            curves, columns=["cohort", "pii_type", "membership", "loss", "density"]
        ),
    )


def table_mia_language_losses(
    data=None, *, cohorts=None, value="out_token_mean", pii_types=None, **options
):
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


def _legend(fig, axes, style):
    if style.legend:
        entries = {}
        for ax in axes.flat:
            handles, labels = ax.get_legend_handles_labels()
            entries.update(zip(labels, handles))
        if entries:
            # Keep the PII key in one explanatory row above the panels.  The
            # relation plot has four series; splitting them below the axes makes
            # the x/y relationship harder to scan and wastes the lower margin.
            handles = [Line2D([], [], linestyle="none", marker="", label="PII Type:")]
            labels = ["PII Type:"]
            handles.extend(entries.values())
            labels.extend(entries.keys())
            fig.legend(
                handles,
                labels,
                loc="outside upper center",
                ncol=len(handles),
                frameon=False,
                columnspacing=1.2,
                handletextpad=0.4,
            )


def _distribution_plot(table, style):
    style = style or PaperStyle(width_pt=480)
    frame, curves = table.data, table.density_data
    series = list(
        frame[["cohort", "membership"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    with paper_style(style.dpi), _rc(style):
        fig, axes = _figure(
            style, frame.pii_type.nunique(), table.parameters["columns"], 2.1
        )
        for ax, (pii, group) in zip(axes.flat, frame.groupby("pii_type", sort=False)):
            for i, (cohort, membership) in enumerate(series):
                selected = curves[
                    (curves.pii_type == pii)
                    & (curves.cohort == cohort)
                    & (curves.membership == membership)
                ]
                stats = group[
                    (group.cohort == cohort) & (group.membership == membership)
                ].iloc[0]
                label = _label(cohort, style) + (
                    f" · {membership}" if membership != "All" else ""
                )
                color = style.colors.get(
                    label, style.colors.get(cohort, COLORS[(i + 1) % len(COLORS)])
                )
                if not selected.empty:
                    ax.plot(
                        selected.loss,
                        selected.density,
                        label=label,
                        color=color,
                        linewidth=style.linewidth,
                    )
                elif stats.samples:
                    ax.axvline(
                        stats["mean"],
                        label=label + " (constant)",
                        color=color,
                        linestyle=":",
                        linewidth=style.linewidth,
                    )
            title = _label(pii, style)
            if table.parameters["value"] == "reference":
                attacks = group.drop_duplicates("cohort")
                title += f"\n{table.parameters['metric']}: " + "; ".join(
                    f"{_label(r.cohort, style)} {r.attack_pct:.1f}%"
                    if np.isfinite(r.attack_pct)
                    else f"{_label(r.cohort, style)}: N/A"
                    for r in attacks.itertuples()
                )
            xlabel = LOSS_LABELS[table.parameters["value"]]
            if table.parameters["value"] == "reference":
                xlabel += f" (reference {table.parameters['ref_idx']})"
            ax.set(title=title, xlabel=xlabel, ylabel="Density", ylim=(0, None))
            if style.xlim:
                ax.set_xlim(style.xlim)
            ax.grid(alpha=0.15)
            if group.samples.sum() == 0:
                ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center")
        _legend(fig, axes, style)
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
        else {
            "0% → 50%": ["0%", "50%"],
            "50% → 95%": ["50%", "95%"],
            "0% → 95%": ["0%", "95%"],
        },
        "comparisons",
    )
    frame = _cohorts(data, cohorts, signal_column=signal_column, pii_types=pii_types)
    keys = ["sample_id", "pii_type"]
    if matched:
        if frame.sample_id.isna().any():
            raise DataError(
                "Matched comparisons require user_id or original_idx in every prepared input"
            )
        if frame.duplicated(["cohort", *keys]).any():
            raise DataError("Duplicate sample identities within a matched cohort")
    results = []
    for label, pair in comparisons.items():
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(v not in cohorts for v in pair)
        ):
            raise ValueError(f"Comparison {label!r} must name two configured cohorts")
        before, after = [frame[frame.cohort == value] for value in pair]
        joined = (
            before.merge(
                after, on=keys, suffixes=("_before", "_after"), validate="one_to_one"
            )
            if matched
            else None
        )
        if matched and any(
            not np.array_equal(a, b)
            for a, b in zip(joined.in_out_before, joined.in_out_after)
        ):
            raise DataError(
                f"Reference membership/order differs between matched samples in {label}"
            )
        for pii in frame.pii_type.unique():
            left, right = before[before.pii_type == pii], after[after.pii_type == pii]
            for statistic, column in (
                ("L_in", "L_in"),
                ("L_out", "L_out"),
                ("LR", f"LR_{lr_reduction}"),
            ):
                sign = (
                    -1
                    if statistic == "LR" and lr_direction == "after_minus_before"
                    else 1
                )
                if matched:
                    group = joined[joined.pii_type == pii]
                    delta = sign * (
                        group[f"{column}_before"] - group[f"{column}_after"]
                    )
                    mean, std, samples = delta.mean(), delta.std(), int(delta.count())
                    before_mean, after_mean = (
                        group[f"{column}_before"].mean(),
                        group[f"{column}_after"].mean(),
                    )
                else:
                    before_mean, after_mean = left[column].mean(), right[column].mean()
                    mean, std, samples = (
                        sign * (before_mean - after_mean),
                        np.nan,
                        np.nan,
                    )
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
        "mia_loss_differences",
        data,
        pd.DataFrame(results),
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
    with paper_style(style.dpi), _rc(style):
        fig, axes = _figure(style, 3, 3, 2.8)
        for ax, (statistic, group) in zip(
            axes.flat, frame.groupby("statistic", sort=False)
        ):
            matrix = group.pivot(index="pii_type", columns="comparison", values="mean")
            matrix = matrix.reindex(
                index=frame.pii_type.unique(), columns=frame.comparison.unique()
            )
            direction = (
                table.parameters["lr_direction"].replace("_", " ")
                if statistic == "LR"
                else "before minus after"
            )
            _matrix(ax, fig, matrix, style, f"{statistic}\n{direction}", signed=True)
    return PaperPlot(fig, axes, table, style)


NAMES = (
    "mia_rmia_comparison",
    "mia_rmia_detection_relation",
    "mia_rmia_detection_relation_by_metric",
    "mia_loss_comparison",
    "mia_language_losses",
    "mia_scrubber_losses",
    "mia_membership_losses",
    "mia_loss_differences",
)
PLOTS = {name: globals()[f"plot_{name}"] for name in NAMES}
TABLES = {name: globals()[f"table_{name}"] for name in NAMES}
