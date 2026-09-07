"""Editable MIA figures ported from multimodal_memorization/notebooks/scrub.ipynb."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .data import DataError, sha256, write_json
from .mia_data import METRICS, MIAData, pool_pairs
from .paper import PaperPlot, PaperStyle, PaperTable, _rc
from .style import paper_style

ONION_CSV = "onion_w_benign/reference_pii_losses/smol_rmia_6refs_raw.csv"
PRIVASIS_CSV = "privasis/reference_pii_losses/privasis_rmia_4refs_raw.csv"
MEMBERS = "privasis/reference_pii_losses/*/*_members.pkl"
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
}
ORDER = [
    "scenario0",
    "redacted",
    "removed",
    "random",
    "shuffle",
    "regen",
    "de_regen",
    "jap_regen",
    "openpipe",
    "piiranha",
    "presidio",
    "privacy_filter",
    "privasis",
    "scrubadub",
]
COLORS = [
    "#6F777C",
    "#D55E00",
    "#139FCD",
    "#8A5FA8",
    "#009E73",
    "#C18B19",
    "#052B38",
    "#CC79A7",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<"]


class MIATable(PaperTable):
    def preview(self, *, digits=1, style=None):
        # A plot's compact height must not squeeze dozens of table rows together.
        style = style or PaperStyle(width_pt=480)
        height = max(style.height_in or 0, 0.35 + 0.19 * (len(self.data) + 1))
        return super().preview(digits=digits, style=replace(style, height_in=height))

    def _display(self, digits):
        columns = self.parameters["display_columns"]
        headers = [label for _, label in columns]
        rows = []
        for _, row in self.data.iterrows():
            values = []
            for column, _ in columns:
                value = row[column]
                if pd.isna(value):
                    values.append("N/A")
                elif isinstance(value, (float, np.floating)):
                    values.append(f"{value:.{digits}f}")
                else:
                    values.append(LABELS.get(str(value), str(value)))
            rows.append(values)
        return headers, rows

    def _sidecars(self, stem, kind, paths, settings):
        csv = stem.with_suffix(".csv")
        csv.write_text(self.data.to_csv(index=False, float_format="%.17g"))
        caption = stem.with_suffix(".caption.txt")
        caption.write_text(self.caption + "\n")
        write_json(
            stem.with_suffix(f".{kind}.json"),
            {
                "visual": self.name,
                "kind": kind,
                "parameters": self.parameters,
                "settings": settings,
                "data_root": self.data_root,
                "selected_input_sha256": self.sources,
                "validation_scope": "Processed input schemas, reference/resample identities and selected live-file hashes; no inference or checkpoint audit.",
                "code_sha256": {
                    name: sha256(Path(__file__).parent / name)
                    for name in (
                        "mia.py",
                        "mia_data.py",
                        "mia_comparisons.py",
                        "paper.py",
                        "paper_cli.py",
                        "style.py",
                    )
                },
                "output_sha256": {p.name: sha256(p) for p in [*paths, csv, caption]},
            },
        )


@lru_cache(maxsize=1)
def _default_data():
    return MIAData()


def _start(data):
    data = data or _default_data()
    data.begin()
    return data


def _select(frame, *, pii_types, strategies, baseline=False):
    for column, values in (("pii_type", pii_types), ("strategy", strategies)):
        if values == "all":
            continue
        if (
            not isinstance(values, (list, tuple))
            or not values
            or len(set(values)) != len(values)
        ):
            raise ValueError(
                f"{column} selection must be 'all' or a nonempty unique list"
            )
        if missing := set(values) - set(frame[column]):
            raise DataError(f"Unavailable {column} selections: {sorted(missing)}")
        allowed = (
            [*values, "scenario0"] if baseline and column == "strategy" else values
        )
        frame = frame[frame[column].isin(allowed)]
    if frame.empty:
        raise DataError("No measurements match the selected PII types and strategies")
    return frame


def _summary(frame, keys, *, metric):
    result = (
        frame.groupby(keys, dropna=False, sort=False)
        .score.agg(
            mean_pct="mean", std_pct="std", valid_draws="count", total_draws="size"
        )
        .reset_index()
    )
    result["metric"] = metric
    return result


def _table(name, data, frame, caption, parameters, *, by_ref=False):
    columns = [("strategy", "Strategy"), ("pii_type", "PII type")]
    if by_ref:
        columns.append(("ref_idx", "Reference"))
    if "protection_pct" in frame:
        columns.append(("protection_pct", "Protection %"))
    columns += [("mean_pct", "MIA %"), ("std_pct", "SD (pp)"), ("valid_draws", "Draws")]
    if "detection_pct" in frame:
        columns.append(("detection_pct", "Detection %"))
    return MIATable(
        name,
        frame,
        caption,
        {**parameters, "display_columns": columns},
        dict(data.used),
        str(data.root),
    )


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
    result = _summary(
        frame,
        ["model", "dataset", "pii_type", "strategy", "protection_pct"],
        metric=metric,
    )
    return _table(
        "mia_redaction",
        data,
        result,
        f"RMIA {metric} (%) versus configured PII protection percentage. "
        f"Mean ± SD across {'adjacent-pair averages of ' if pair_pooling else ''}reference/resampling draws; "
        f"SD describes these draws, not a confidence interval or independent training runs. "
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
    frame = data.results(csv, metric=metric, family="scrubber")
    if pair_pooling:
        frame = pool_pairs(frame)
    result = _summary(
        frame, ["model", "dataset", "pii_type", "strategy"], metric=metric
    )
    identities = result[["strategy", "model", "dataset"]].drop_duplicates()
    if identities.strategy.duplicated().any():
        raise DataError(
            "Several model/dataset identities share a strategy; select one comparison CSV"
        )
    # Complete the measured strategy/type grid before filtering, so a known
    # strategy with no samples of the selected PII type is explicitly N/A.
    grid = identities.merge(
        pd.DataFrame({"pii_type": frame.pii_type.unique()}), how="cross"
    )
    result = grid.merge(
        result,
        on=["strategy", "model", "dataset", "pii_type"],
        how="left",
        validate="one_to_one",
    )
    result = _select(result, pii_types=pii_types, strategies=strategies)
    result["metric"] = metric
    result[["valid_draws", "total_draws"]] = (
        result[["valid_draws", "total_draws"]].fillna(0).astype(int)
    )
    if show_detection:
        # A missing MIA measurement does not erase a known detection rate.
        result = result.merge(
            data.detection(),
            on=["strategy", "pii_type"],
            how="left",
            validate="many_to_one",
        )
    return _table(
        "mia_scrubbers",
        data,
        result,
        f"RMIA {metric} (%) by scrubber and PII type, averaged across "
        f"{'paired ' if pair_pooling else ''}reference/resampling draws. "
        "Missing measurements are N/A, not zero. "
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


def _loss_summary(data, *, metric, by_ref, **options):
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    trials = data.loss_trials(**options)
    keys = ["model", "dataset", "strategy", "pii_type"] + (
        ["ref_idx"] if by_ref else []
    )
    frame = trials.assign(score=trials[metric])
    return _summary(frame, keys, metric=metric)


def _loss_options(options):
    return (
        dict(
            signal_column="pii_losses",
            num_refs=4,
            resamples=100,
            sample_fraction=0.95,
            seed=42,
            pii_types="all",
            strategies="all",
            exclude={},
        )
        | options
    )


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
            + "; ".join(
                f"{strategy}: {', '.join(types)}"
                for strategy, types in options["exclude"].items()
            )
            + ". "
        )
    return caption


def table_mia_loss_attack(
    data=None, *, metric="TPR@5%FPR", members_glob=MEMBERS, **options
):
    data = _start(data)
    options = _loss_options(options)
    result = _loss_summary(
        data, metric=metric, by_ref=False, members_glob=members_glob, **options
    )
    return _table(
        "mia_loss_attack",
        data,
        result,
        f"{metric} (%). " + _loss_caption(options),
        dict(metric=metric, members_glob=members_glob, **options),
    )


def table_mia_detection_relation(
    data=None,
    *,
    metric="AUC",
    members_glob=MEMBERS,
    panels="pii_type",
    error_scale=1.0,
    columns=2,
    **options,
):
    if panels not in {"pii_type", "reference"} or error_scale < 0:
        raise ValueError(
            "panels must be pii_type/reference and error_scale nonnegative"
        )
    data = _start(data)
    options = _loss_options(options)
    result = _loss_summary(
        data, metric=metric, by_ref=True, members_glob=members_glob, **options
    )
    result = result.merge(
        data.detection(),
        on=["strategy", "pii_type"],
        how="left",
        validate="many_to_one",
    )
    # Detection input is TPR; expose and plot its complementary FNR.
    result["pearson_r"] = np.nan
    result["correlation_points"] = 0
    for _, group in result.groupby(["pii_type", "ref_idx"]):
        valid = group[["mean_pct", "detection_pct"]].dropna()
        r = np.nan
        if len(valid) >= 2 and (valid.std() > 0).all():
            r = float(np.corrcoef(valid.mean_pct, valid.detection_pct)[0, 1])
        result.loc[group.index, "pearson_r"] = r
        result.loc[group.index, "correlation_points"] = len(valid)
    return _table(
        "mia_detection_relation",
        data,
        result,
        f"PII detection FNR (100 − TPR) (%) versus loss-attack {metric} (%), joined by scrubber and PII type. "
        f"Bars are {error_scale:g}×resampling SD, not confidence intervals. "
        "Pearson r is descriptive across the displayed scrubbers within each reference/PII group; "
        "missing detection or attack measurements are omitted from the scatter and retained as N/A in the CSV. "
        "Detection rates come from scrub.ipynb cell 5. " + _loss_caption(options),
        dict(
            metric=metric,
            members_glob=members_glob,
            panels=panels,
            error_scale=error_scale,
            columns=columns,
            **options,
        ),
        by_ref=True,
    )


def _label(value, style):
    return style.labels.get(str(value), LABELS.get(str(value), str(value)))


def _order(values):
    return sorted(
        set(values),
        key=lambda v: (ORDER.index(v) if v in ORDER else len(ORDER), str(v)),
    )


def _figure(style, count, columns, height):
    if int(columns) != columns or columns <= 0:
        raise ValueError("columns must be a positive integer")
    columns = min(count, int(columns))
    rows = int(np.ceil(count / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=(style.width_pt / 72.27, style.height_in or height * rows),
        sharex=style.sharex,
        sharey=style.sharey,
        layout="constrained",
    )
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    if style.title:
        fig.suptitle(style.title)
    return fig, axes


def plot_mia_redaction(data=None, *, style=None, **options):
    table = table_mia_redaction(data, **options)
    style = style or PaperStyle(width_pt=480)
    frame = table.data
    piis, strategies = list(frame.pii_type.unique()), _order(frame.strategy)
    with paper_style(style.dpi), _rc(style):
        fig, axes = _figure(style, len(piis), table.parameters["columns"], 2.15)
        for ax, pii in zip(axes.flat, piis):
            for i, strategy in enumerate(strategies):
                rows = frame[
                    (frame.pii_type == pii) & (frame.strategy == strategy)
                ].sort_values("protection_pct")
                if rows.empty:
                    continue
                ax.errorbar(
                    rows.protection_pct,
                    rows.mean_pct,
                    yerr=rows.std_pct,
                    fmt=MARKERS[
                        (list(frame.pii_type.unique()).index(curve) if curve_key == "pii_type" else i)
                        % len(MARKERS)
                    ],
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
            fig.legend(
                handles,
                labels,
                loc="outside lower center",
                ncol=min(4, len(labels)),
                frameon=False,
            )
    return PaperPlot(fig, axes, table, style)


def _heatmaps(table, style, show_detection=False):
    frame = table.data
    # Several backbones with identical strategy labels must remain separate.
    identities = frame[["model", "dataset", "strategy"]].drop_duplicates()
    if identities.strategy.duplicated().any():
        raise DataError(
            "Several model/dataset identities share a strategy; narrow the CSV or pickle glob"
        )
    strategies, piis = _order(frame.strategy), list(frame.pii_type.unique())
    views = [("mean_pct", f"{table.parameters['metric']} (%)", "YlOrRd")]
    if show_detection:
        views.append(("detection_pct", "PII detection TPR (%)", "Blues"))
    with paper_style(style.dpi), _rc(style):
        fig, axes = _figure(style, len(views), len(views), 2.8)
        for ax, (value, title, palette) in zip(axes.flat, views):
            matrix = frame.pivot(
                index="pii_type", columns="strategy", values=value
            ).reindex(index=piis, columns=strategies)
            cmap = plt.get_cmap(palette).with_extremes(bad="#E7E8E9")
            artist = ax.imshow(
                matrix.to_numpy(float), vmin=0, vmax=100, cmap=cmap, aspect="auto"
            )
            ax.set_xticks(
                range(len(strategies)),
                [_label(s, style) for s in strategies],
                rotation=40,
                ha="right",
            )
            ax.set_yticks(range(len(piis)), [_label(p, style) for p in piis])
            ax.set_title(title)
            for (row, col), number in np.ndenumerate(matrix.to_numpy(float)):
                if style.annotate or not np.isfinite(number):
                    ax.text(
                        col,
                        row,
                        f"{number:.1f}" if np.isfinite(number) else "N/A",
                        ha="center",
                        va="center",
                        fontsize=style.font_size - 1,
                        color="white" if number > 65 else "#17252D",
                    )
            fig.colorbar(artist, ax=ax, shrink=0.75, pad=0.02)
    return PaperPlot(fig, axes, table, style)


def plot_mia_scrubbers(data=None, *, style=None, **options):
    table = table_mia_scrubbers(data, **options)
    return _heatmaps(
        table,
        style or PaperStyle(width_pt=480, annotate=True),
        table.parameters["show_detection"],
    )


def plot_mia_loss_attack(data=None, *, style=None, **options):
    return _heatmaps(
        table_mia_loss_attack(data, **options),
        style or PaperStyle(width_pt=480, annotate=True),
    )


def _aggregate_reference_summaries(frame):
    """Pool per-reference draw summaries without discarding between-ref variance."""
    keys = ["model", "dataset", "strategy", "pii_type", "metric", "detection_pct"]

    def pool(group):
        counts = group.valid_draws.to_numpy(float)
        means = group.mean_pct.to_numpy(float)
        stds = group.std_pct.fillna(0).to_numpy(float)
        total = counts.sum()
        mean = np.average(means, weights=counts) if total else np.nan
        variance = (
            np.sum((counts - 1) * stds**2 + counts * (means - mean) ** 2)
            / (total - 1)
            if total > 1
            else np.nan
        )
        return pd.Series(
            {
                "ref_idx": "all",
                "mean_pct": mean,
                "std_pct": np.sqrt(variance),
                "valid_draws": int(total),
                "total_draws": int(group.total_draws.sum()),
                "pearson_r": np.nan,
                "correlation_points": 0,
            }
        )

    return frame.groupby(keys, dropna=False, sort=False).apply(pool).reset_index()


def plot_mia_detection_relation(data=None, *, style=None, **options):
    metrics = options.pop("metrics", None)
    selected_metric = options.pop("metric", "AUC")
    metrics = metrics or [selected_metric]
    members_globs = options.pop("members_globs", None)
    if members_globs is not None:
        if not isinstance(members_globs, dict) or not members_globs:
            raise ValueError("members_globs must be a nonempty cohort-to-glob mapping")
        tables, frames = [], []
        for metric in metrics:
            parts, current_tables = [], []
            for cohort, members_glob in members_globs.items():
                current = table_mia_detection_relation(
                    data,
                    metric=metric,
                    members_glob=members_glob,
                    panels="reference",
                    **options,
                )
                current_tables.append(current)
                parts.append(
                    _aggregate_reference_summaries(current.data).assign(cohort=cohort)
                )
            tables.append(current_tables[0])
            frames.append(pd.concat(parts, ignore_index=True))
    else:
        tables = [
            table_mia_detection_relation(data, metric=m, **options) for m in metrics
        ]
    table = tables[0]
    style = style or PaperStyle(width_pt=480)
    frame = table.data
    if members_globs is not None:
        panel_key, curve_key = "cohort", "pii_type"
    else:
        panel_key, curve_key = (
            ("pii_type", "ref_idx")
            if table.parameters["panels"] == "pii_type"
            else ("ref_idx", "pii_type")
        )
        frames = []
        for current_table in tables:
            current_frame = current_table.data
            if panel_key == "ref_idx":
                current_frame = pd.concat(
                    [current_frame, _aggregate_reference_summaries(current_frame)],
                    ignore_index=True,
                )
            frames.append(current_frame)
    panels = list(frames[0][panel_key].unique())
    with paper_style(style.dpi), _rc(style):
        transposed = panel_key == "cohort" and len(tables) > 1
        columns = len(tables) if transposed else (
            len(panels)
            if panel_key in {"ref_idx", "cohort"}
            else table.parameters["columns"]
        )
        fig, axes = _figure(style, len(panels) * len(tables), columns, 2.1 * len(tables))
        legend_entries = {}
        for row_idx, current_table in enumerate(tables):
          current_frame = frames[row_idx]
          for col_idx, panel in enumerate(panels):
            ax = (
                axes[col_idx, row_idx]
                if transposed
                else axes[row_idx, col_idx]
                if len(tables) > 1
                else axes.flat[col_idx]
            )
            for i, (curve, rows) in enumerate(
                current_frame[current_frame[panel_key] == panel].groupby(curve_key)
            ):
                rows = rows.dropna(subset=["mean_pct", "detection_pct"])
                if rows.empty:
                    continue
                label = (
                    f"Ref {curve}" if curve_key == "ref_idx" else _label(curve, style)
                )
                r = rows.pearson_r.iloc[0]
                if curve_key == "ref_idx":
                    label += f" (r={r:.2f})" if np.isfinite(r) else " (r=N/A)"
                artist = ax.errorbar(
                    100 - rows.detection_pct,
                    rows.mean_pct,
                    yerr=current_table.parameters["error_scale"] * rows.std_pct,
                    fmt=MARKERS[i % len(MARKERS)],
                    linestyle="none",
                    capsize=2,
                    markersize=style.marker_size,
                    color=style.colors.get(str(curve), COLORS[(i + 1) % len(COLORS)]),
                    label=label,
                )
                legend_entries.setdefault(label, artist)
                if style.annotate:
                    for row in rows.itertuples():
                        ax.annotate(
                            _label(row.strategy, style),
                            (100 - row.detection_pct, row.mean_pct),
                            fontsize=style.font_size - 2,
                        )
            ax.set(
                title=(
                    current_table.parameters["metric"]
                    if transposed
                    else _label(panel, style)
                    if panel_key in {"pii_type", "cohort"}
                    else (
                        "All Models"
                        if panel == "all"
                        else f"Target Model Index {panel}"
                    )
                )
                if (col_idx == 0 if transposed else row_idx == 0)
                else "",
                xlabel="PII Removal FNR (%)"
                if (col_idx == len(panels) - 1 if transposed else row_idx == len(tables) - 1)
                else "",
                ylabel=(f"{_label(panel, style)} (%)" if row_idx == 0 else "")
                if transposed
                else f"{current_table.parameters['metric']} (%)",
                xlim=style.xlim or (-3, 103),
            )
            ax.grid(alpha=0.15)
          row_axes = axes[: len(panels), row_idx] if transposed else (
              axes[row_idx, : len(panels)] if len(tables) > 1 else axes.flat
          )
          if style.ylim:
            row_ylim = style.ylim
          else:
            error = (
                current_table.parameters["error_scale"]
                * current_frame.std_pct.fillna(0)
            )
            lower = current_frame.mean_pct - error
            upper = current_frame.mean_pct + error
            finite = np.isfinite(lower) & np.isfinite(upper)
            y_min, y_max = lower[finite].min(), upper[finite].max()
            padding = max(0.5, 0.08 * (y_max - y_min))
            row_ylim = (max(0, y_min - padding), min(100, y_max + padding))
          for row_ax in row_axes:
            row_ax.set_ylim(row_ylim)
        if style.legend and legend_entries:
            if curve_key == "pii_type":
                handles = [
                    Line2D([], [], linestyle="none", marker="", label="PII Type:")
                ]
                labels = ["PII Type:"]
                handles.extend(legend_entries.values())
                labels.extend(legend_entries.keys())
            else:
                handles = list(legend_entries.values())
                labels = list(legend_entries.keys())
            fig.legend(
                handles,
                labels,
                loc="outside upper center",
                ncol=len(labels),
                frameon=False,
                columnspacing=1.2,
                handletextpad=0.4,
            )
    return PaperPlot(fig, axes, table, style)


PLOTS = {
    "mia_redaction": plot_mia_redaction,
    "mia_scrubbers": plot_mia_scrubbers,
    "mia_loss_attack": plot_mia_loss_attack,
    "mia_detection_relation": plot_mia_detection_relation,
    "mia_detection_by_reference": plot_mia_detection_relation,
}
TABLES = {
    "mia_redaction": table_mia_redaction,
    "mia_scrubbers": table_mia_scrubbers,
    "mia_loss_attack": table_mia_loss_attack,
    "mia_detection_relation": table_mia_detection_relation,
    "mia_detection_by_reference": table_mia_detection_relation,
}


def _new_mias(name, kind, *args, **kwargs):
    # Lazy import keeps shared plot helpers usable from either module.
    from . import mia_comparisons

    registry = mia_comparisons.PLOTS if kind == "plot" else mia_comparisons.TABLES
    return registry[name](*args, **kwargs)


for _name in (
    "mia_rmia_comparison",
    "mia_rmia_detection_relation",
    "mia_rmia_detection_relation_by_metric",
    "mia_loss_comparison",
    "mia_language_losses",
    "mia_scrubber_losses",
    "mia_membership_losses",
    "mia_loss_differences",
):
    PLOTS[_name] = partial(_new_mias, _name, "plot")
    TABLES[_name] = partial(_new_mias, _name, "table")
