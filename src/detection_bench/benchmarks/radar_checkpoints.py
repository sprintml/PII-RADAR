"""Masking coverage of every `radar_ckpts` checkpoint: the training curve and the matched-precision comparison.

`notebooks/benchmark_eval_radar.ipynb` scores the 26 `radar_ckpts_<step>` tags (`scrubber_names.RADAR_CHECKPOINT_TAGS`,
written by `bash_scripts/detection_bench/run_radar_checkpoints.sbatch`) under the masking-coverage policy of `benchmark_eval.ipynb`: each
checkpoint's source gate is re-read at every threshold of `mask_coverage_sweep.COPY_THRESHOLD_GRID` and pooled by
`mask_coverage_sweep.sweep_frame`, so every number here is a cell the masking tables would print. This module turns the
stacked sweep frame into what the notebook shows: the scores over training at one threshold, the best threshold of
each checkpoint, and each checkpoint's recall at a reference system's precision.

The last is the fair comparison across checkpoints. A checkpoint that edits more at a fixed threshold buys recall with
precision, so a lower FNR at one threshold may only be a shifted operating point. Raising the copy threshold selects a
superset of the tokens, so each checkpoint traces a precision-recall path over the grid; reading every path at the
same precision compares the checkpoints at one operating point.

`notebooks/benchmark_shape_eval_radar.ipynb` reads the same checkpoints for replacement quality: each per-system table
of the shape notebook (`surrogate_outcomes.Outcomes.pooled` / `.by_kind`, `radar_conditioning.Conditioning.own` /
`.summary`, `value_ranks.Ranks.cells`) is keyed by system, and `step_lines_figure` / `kind_panels_figure` draw its
checkpoint rows against the training step with the reference systems as horizontal lines.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import cycle, pairwise
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..common.plot_utils import COLOR_BY_SCRUBBER, FANCY_NAMES, REFERENCE_LINE_STYLE
from ..common.scrubber_names import RADAR_CHECKPOINT_PREFIX
from . import mask_coverage
from .mask_coverage_sweep import METRIC_NAMES, METRIC_STYLES, METRICS, POOLED_BENCHMARK, sweep_frame

STEP: Final = "step"
FIGURE_SIZE_IN: Final = (10.0, 3.4)
STEP_PALETTE: Final = "viridis"
REFERENCE_STYLE: Final = {"color": "black", "linestyle": "--", "linewidth": 1.2}
# One dash pattern per reference system, in the order the references are passed: dashed, dotted, dash-dot.
REFERENCE_DASHES: Final = ((0, (5, 2)), (0, (1, 1.5)), (0, (4, 1.5, 1, 1.5)))
CHECKPOINT_COLOR: Final = "#0072B2"
SYSTEM_MARKERS: Final = ("o", "s", "^", "D", "v", "P")
KIND_PANEL_COLUMNS: Final = 4
KIND_PANEL_HEIGHT_IN: Final = 2.3


def checkpoint_step(system: str) -> int | None:
    """The training step a `radar_ckpts_<step>` tag names; None for any other system."""
    if not system.startswith(RADAR_CHECKPOINT_PREFIX):
        return None
    return int(system.removeprefix(RADAR_CHECKPOINT_PREFIX))


def system_order(systems: Iterable[str]) -> list[str]:
    """Checkpoints by training step first, then every other system by name."""
    return sorted(set(systems), key=lambda system: (checkpoint_step(system) is None, checkpoint_step(system) or 0, system))


def with_steps(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` with each row's training step (`<NA>` for a system that is no checkpoint)."""
    return frame.assign(**{STEP: frame.scrubber.map(checkpoint_step).astype("Int64")})


def sweep_systems(
    results_by_threshold: Mapping[float, Sequence[Mapping]], systems: Iterable[str], **kwargs: object
) -> pd.DataFrame:
    """`sweep_frame` of every system, stacked in `system_order`, with the training step of each row."""
    frames = [sweep_frame(results_by_threshold, system, **kwargs) for system in system_order(systems)]
    if not frames:
        raise ValueError("No systems to sweep")
    return with_steps(pd.concat(frames, ignore_index=True))


def at_threshold(sweep: pd.DataFrame, threshold: float, *, benchmark: str = POOLED_BENCHMARK) -> pd.DataFrame:
    """The rows of one benchmark (by default the complete-gold micro average) at one copy threshold."""
    rows = sweep[sweep.copy_threshold.eq(threshold) & sweep.benchmark.eq(benchmark)]
    if rows.empty:
        raise ValueError(f"No sweep rows for {benchmark!r} at copy threshold {threshold:g}")
    return rows


def curve_table(sweep: pd.DataFrame, threshold: float, *, benchmark: str = POOLED_BENCHMARK) -> pd.DataFrame:
    """Precision, recall and F1 per (level, metric) column, one row per system in `system_order`, at one threshold."""
    rows = at_threshold(sweep, threshold, benchmark=benchmark)
    table = rows.pivot(index="scrubber", columns="level", values=list(METRICS)).swaplevel(axis=1)
    columns = [(level, metric) for level in mask_coverage.LEVELS for metric in METRICS]
    table = table.reindex(index=system_order(table.index), columns=columns)
    table.columns = pd.MultiIndex.from_tuples(
        [(mask_coverage.LEVEL_NAMES[level], METRIC_NAMES[metric]) for level, metric in columns]
    )
    table.insert(0, ("", "Step"), pd.array([checkpoint_step(system) for system in table.index], dtype="Int64"))
    return table


def best_thresholds(sweep: pd.DataFrame, *, benchmark: str = POOLED_BENCHMARK) -> pd.DataFrame:
    """Per (system, level): the grid threshold with the highest F1, and its precision, recall and F1."""
    rows = sweep[sweep.benchmark.eq(benchmark)].dropna(subset=["f1"])
    if rows.empty:
        raise ValueError(f"No scored sweep rows for {benchmark!r}")
    best = rows.loc[rows.groupby(["scrubber", "level"]).f1.idxmax()]
    order = {system: rank for rank, system in enumerate(system_order(best.scrubber))}
    best = best.assign(_order=best.scrubber.map(order)).sort_values(["_order", "level"])
    return best[["scrubber", STEP, "level", "copy_threshold", *METRICS]].reset_index(drop=True)


def recall_at_precision(points: Sequence[tuple[float, float]], target: float) -> tuple[float, bool]:
    """The highest recall a precision-recall path reaches without its precision falling below `target`.

    `points` are `(precision, recall)` pairs in copy-threshold order. Feasible operating points are the grid points
    with precision at or above the target and, on every consecutive pair whose precisions bracket it, the point where
    the straight segment between them crosses it. The result is the best feasible recall (NaN when the target lies
    above every precision on the path), and whether it is only a lower bound: the path still sits above the target at
    its last threshold, so a higher threshold than the grid holds could trade more precision for recall.
    """
    clean = [(precision, recall) for precision, recall in points if not (math.isnan(precision) or math.isnan(recall))]
    feasible = [recall for precision, recall in clean if precision >= target]
    for (p0, r0), (p1, r1) in pairwise(clean):
        if min(p0, p1) < target < max(p0, p1):
            feasible.append(r0 + (target - p0) * (r1 - r0) / (p1 - p0))
    if not feasible:
        return math.nan, False
    return max(feasible), clean[-1][0] >= target


def matched_precision(
    sweep: pd.DataFrame, targets: Mapping[str, float], *, benchmark: str = POOLED_BENCHMARK
) -> pd.DataFrame:
    """Every system's `recall_at_precision` per level, at `targets[level]`, read along its copy-threshold path."""
    rows = []
    for (system, level), group in sweep[sweep.benchmark.eq(benchmark)].groupby(["scrubber", "level"]):
        if level not in targets:
            continue
        path = group.sort_values("copy_threshold")
        recall, lower_bound = recall_at_precision(list(zip(path.precision, path.recall)), targets[level])
        rows.append(
            {
                "scrubber": system,
                STEP: checkpoint_step(system),
                "level": level,
                "target_precision": targets[level],
                "recall": recall,
                "fnr": 1 - recall,
                "lower_bound": lower_bound,
            }
        )
    if not rows:
        raise ValueError(f"No sweep rows for {benchmark!r} at the levels {sorted(targets)}")
    frame = pd.DataFrame(rows)
    order = {system: rank for rank, system in enumerate(system_order(frame.scrubber))}
    frame = frame.assign(_order=frame.scrubber.map(order)).sort_values(["_order", "level"]).drop(columns="_order")
    return frame.astype({STEP: "Int64"}).reset_index(drop=True)


def _figure_legend(figure: Figure, axis: plt.Axes, references: Sequence[str], *, max_columns: int) -> None:
    """Move `axis`'s seaborn legend below the figure, with one dashed entry naming the reference systems."""
    legend = axis.get_legend()
    handles = list(legend.legend_handles) if legend is not None else []
    labels = [text.get_text() for text in legend.texts] if legend is not None else []
    if legend is not None:
        legend.remove()
    if references:
        handles.append(Line2D([], [], **REFERENCE_STYLE))
        labels.append(f"{', '.join(references)} (dashed)")
    if handles:
        figure.legend(handles=handles, labels=labels, loc="outside lower center", ncol=min(len(handles), max_columns))


def curve_figure(
    sweep: pd.DataFrame, threshold: float, *, references: Sequence[str] = (), benchmark: str = POOLED_BENCHMARK
) -> Figure:
    """Precision, recall and F1 of the checkpoints over training at one threshold, token level left and span right.

    Each reference system is a dashed horizontal line per metric, in that metric's colour.
    """
    rows = at_threshold(sweep, threshold, benchmark=benchmark)
    figure, axes = plt.subplots(1, len(mask_coverage.LEVELS), sharey=True, figsize=FIGURE_SIZE_IN, layout="constrained")
    for axis, level in zip(axes, mask_coverage.LEVELS, strict=True):
        level_rows = rows[rows.level.eq(level)]
        curve = level_rows[level_rows[STEP].notna()].melt(
            id_vars=[STEP], value_vars=list(METRICS), var_name="metric", value_name="score"
        )
        curve = curve.assign(metric=curve.metric.map(METRIC_NAMES), **{STEP: curve[STEP].astype(int)})
        sns.lineplot(
            data=curve, x=STEP, y="score", hue="metric", style="metric", ax=axis,
            palette={METRIC_NAMES[m]: METRIC_STYLES[m]["color"] for m in METRICS},
            markers={METRIC_NAMES[m]: METRIC_STYLES[m]["marker"] for m in METRICS}, dashes=False,
            legend=axis is axes[0],
        )
        for reference in references:
            reference_rows = level_rows[level_rows.scrubber.eq(reference)]
            for metric in METRICS:
                for value in reference_rows[metric]:
                    axis.axhline(value, **{**REFERENCE_STYLE, "color": METRIC_STYLES[metric]["color"]})
        axis.set_title(f"{mask_coverage.LEVEL_NAMES[level]} level")
        axis.set_xlabel("Training step")
        axis.set_ylabel("Score")
        axis.grid(axis="y")
    _figure_legend(figure, axes[0], references, max_columns=len(METRICS) + 1)
    figure.suptitle(f"{mask_coverage.POOLED_HEAD if benchmark == POOLED_BENCHMARK else benchmark}, copy threshold {threshold:g}")
    return figure


def benchmark_recall_figure(sweep: pd.DataFrame, threshold: float, *, references: Sequence[str] = ()) -> Figure:
    """Recall of every checkpoint over training on each benchmark at one threshold, token level left and span right.

    Recall only: SPY and Privasis gold names one person, so their precision measures the annotation.
    """
    rows = sweep[sweep.copy_threshold.eq(threshold) & sweep.benchmark.ne(POOLED_BENCHMARK)]
    if rows.empty:
        raise ValueError(f"No per-benchmark sweep rows at copy threshold {threshold:g}")
    figure, axes = plt.subplots(1, len(mask_coverage.LEVELS), sharey=True, figsize=FIGURE_SIZE_IN, layout="constrained")
    heads = sorted(rows["head"].unique())
    palette = dict(zip(heads, sns.color_palette("colorblind", len(heads))))
    for axis, level in zip(axes, mask_coverage.LEVELS, strict=True):
        level_rows = rows[rows.level.eq(level)]
        curve = level_rows[level_rows[STEP].notna()].astype({STEP: int})
        sns.lineplot(
            data=curve, x=STEP, y="recall", hue="head", hue_order=heads, palette=palette, marker="o", ax=axis,
            legend=axis is axes[0],
        )
        for reference in references:
            for row in level_rows[level_rows.scrubber.eq(reference)].itertuples():
                axis.axhline(row.recall, **{**REFERENCE_STYLE, "color": palette[row.head], "linewidth": 0.9})
        axis.set_title(f"{mask_coverage.LEVEL_NAMES[level]} level")
        axis.set_xlabel("Training step")
        axis.set_ylabel("Recall")
        axis.grid(axis="y")
    _figure_legend(figure, axes[0], references, max_columns=4)
    figure.suptitle(f"Recall per benchmark, copy threshold {threshold:g}")
    return figure


def tradeoff_figure(
    sweep: pd.DataFrame,
    *,
    references: Sequence[str] = (),
    marked_threshold: float | None = None,
    benchmark: str = POOLED_BENCHMARK,
) -> Figure:
    """The precision-recall path each checkpoint traces over the copy-threshold grid, coloured by training step.

    Token level left, span level right. References are dashed black paths; `marked_threshold` rings each path's point
    at that threshold.
    """
    rows = sweep[sweep.benchmark.eq(benchmark)]
    if rows.empty:
        raise ValueError(f"No sweep rows for {benchmark!r}")
    figure, axes = plt.subplots(1, len(mask_coverage.LEVELS), figsize=FIGURE_SIZE_IN, layout="constrained")
    norm = plt.Normalize(rows[STEP].min(), rows[STEP].max())
    for axis, level in zip(axes, mask_coverage.LEVELS, strict=True):
        level_rows = rows[rows.level.eq(level)].sort_values([STEP, "copy_threshold"])
        checkpoints = level_rows[level_rows[STEP].notna()].astype({STEP: int})
        sns.lineplot(
            data=checkpoints, x="recall", y="precision", hue=STEP, hue_norm=norm, palette=STEP_PALETTE,
            units="scrubber", estimator=None, sort=False, marker="o", markersize=3.5, linewidth=1.0,
            legend=False, ax=axis,
        )
        for reference in references:
            path = level_rows[level_rows.scrubber.eq(reference)]
            axis.plot(path.recall, path.precision, marker="o", markersize=3.5, **REFERENCE_STYLE)
        if marked_threshold is not None:
            marked = level_rows[level_rows.copy_threshold.eq(marked_threshold)]
            axis.scatter(
                marked.recall, marked.precision, s=40, facecolors="none", edgecolors="black", linewidths=0.8, zorder=3
            )
        axis.set_title(f"{mask_coverage.LEVEL_NAMES[level]} level")
        axis.set_xlabel("Recall")
        axis.set_ylabel("Precision")
        axis.grid(True, **{key: value for key, value in REFERENCE_LINE_STYLE.items() if key != "color"})
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=STEP_PALETTE)
    figure.colorbar(mappable, ax=axes, label="Training step")
    marked_note = f"; rings at copy threshold {marked_threshold:g}" if marked_threshold is not None else ""
    reference_note = f"; dashed: {', '.join(references)}" if references else ""
    figure.suptitle(f"Precision-recall over the copy-threshold grid{reference_note}{marked_note}")
    return figure


def systems_tradeoff_figure(
    sweep: pd.DataFrame,
    systems: Sequence[str],
    *,
    marked_threshold: float | None = None,
    names: Mapping[str, str] | None = None,
    colors: Mapping[str, str] | None = None,
    benchmark: str = POOLED_BENCHMARK,
) -> Figure:
    """The precision-recall path each of `systems` traces over the copy-threshold grid, one colour per system
    (`colors`, else `COLOR_BY_SCRUBBER`; named by `names`, else `FANCY_NAMES`), token level left and span level right.
    `marked_threshold` rings each path's point at that threshold."""
    names = {**FANCY_NAMES, **(names or {})}
    colors = {**COLOR_BY_SCRUBBER, **(colors or {})}
    rows = sweep[sweep.benchmark.eq(benchmark) & sweep.scrubber.isin(systems)]
    absent = [system for system in systems if system not in set(rows.scrubber)]
    if absent:
        raise ValueError(f"No {benchmark!r} sweep rows for {absent}")
    markers = dict(zip(systems, cycle(SYSTEM_MARKERS)))
    figure, axes = plt.subplots(1, len(mask_coverage.LEVELS), figsize=FIGURE_SIZE_IN, layout="constrained")
    for axis, level in zip(axes, mask_coverage.LEVELS, strict=True):
        level_rows = rows[rows.level.eq(level)].sort_values("copy_threshold")
        for system in systems:
            path = level_rows[level_rows.scrubber.eq(system)]
            axis.plot(path.recall, path.precision, color=colors.get(system), marker=markers[system],
                      markersize=3.5, linewidth=1.3, label=names.get(system, system))
        if marked_threshold is not None:
            marked = level_rows[level_rows.copy_threshold.eq(marked_threshold)]
            axis.scatter(
                marked.recall, marked.precision, s=40, facecolors="none", edgecolors="black", linewidths=0.8, zorder=3
            )
        axis.set_title(f"{mask_coverage.LEVEL_NAMES[level]} level")
        axis.set_xlabel("Recall")
        axis.set_ylabel("Precision")
        axis.grid(True, **{key: value for key, value in REFERENCE_LINE_STYLE.items() if key != "color"})
    handles, labels = axes[0].get_legend_handles_labels()
    if marked_threshold is not None:
        handles.append(Line2D([], [], marker="o", markersize=6, markerfacecolor="none", markeredgecolor="black",
                              linestyle="none"))
        labels.append(f"Copy threshold {marked_threshold:g}")
    figure.legend(handles=handles, labels=labels, loc="outside lower center", ncol=len(handles))
    thresholds = sorted(rows.copy_threshold.unique())
    figure.suptitle(
        f"Precision-recall over the copy-threshold grid, {thresholds[0]:g} (left) to {thresholds[-1]:g} (right)"
    )
    return figure


# --- Replacement quality per checkpoint (`notebooks/benchmark_shape_eval_radar.ipynb`) ----------------------------


def checkpoint_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """The checkpoint rows of a frame indexed by system, in training order, with the step as an integer column."""
    systems = [system for system in system_order(frame.index) if checkpoint_step(system) is not None]
    if not systems:
        raise ValueError("No checkpoint rows")
    return frame.loc[systems].assign(**{STEP: [checkpoint_step(system) for system in systems]})


def conditioning_rows(tables: Mapping[str, pd.DataFrame], *, label: str) -> pd.DataFrame:
    """One row per system: the `label` row of its per-kind conditioning table (`Conditioning.own` or `.summary`)."""
    rows = {system: table.loc[label] for system, table in tables.items() if label in table.index}
    if not rows:
        raise ValueError(f"No conditioning table holds a {label!r} row")
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("scrubber")


def kind_columns(tables: Mapping[str, pd.DataFrame], column: str) -> pd.DataFrame:
    """`column` of every system's per-kind table side by side: kinds x systems, the layout of `Outcomes.by_kind`."""
    if not tables:
        raise ValueError("No tables")
    return pd.DataFrame({system: table[column] for system, table in tables.items()}).rename_axis("label")


def _reference_handles(references: Sequence[str], names: Mapping[str, str]) -> tuple[list[Line2D], list[str]]:
    handles = [Line2D([], [], color="gray", linestyle=dash, linewidth=1.0) for dash in REFERENCE_DASHES]
    return handles[: len(references)], [names.get(reference, reference) for reference in references]


def step_lines_figure(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    references: Sequence[str] = (),
    names: Mapping[str, str] | None = None,
    title: str = "",
    ylabel: str = "Share",
) -> Figure:
    """Each of `columns` of a frame indexed by system, one line per column against the training step of its checkpoint
    rows; every reference system present in the frame is a horizontal line per column in that column's colour, with
    one dash pattern per reference. `names` labels columns and references."""
    if len(references) > len(REFERENCE_DASHES):
        raise ValueError(f"At most {len(REFERENCE_DASHES)} references, got {list(references)}")
    names = dict(names or {})
    curve = checkpoint_rows(frame)
    palette = dict(zip(columns, sns.color_palette("colorblind", len(columns))))
    long = curve.melt(id_vars=[STEP], value_vars=list(columns), var_name="column", value_name="value")
    figure, axis = plt.subplots(figsize=(FIGURE_SIZE_IN[0] * 0.65, FIGURE_SIZE_IN[1] * 1.1), layout="constrained")
    sns.lineplot(data=long, x=STEP, y="value", hue="column", hue_order=list(columns), palette=palette, marker="o",
                 markersize=4, legend=False, ax=axis)
    for dash, reference in zip(REFERENCE_DASHES, references):
        if reference in frame.index:
            for column in columns:
                axis.axhline(frame.at[reference, column], color=palette[column], linestyle=dash, linewidth=1.0)
    handles = [Line2D([], [], color=palette[column], marker="o", markersize=4) for column in columns]
    labels = [names.get(column, column) for column in columns]
    reference_handles, reference_labels = _reference_handles(
        [reference for reference in references if reference in frame.index], names)
    figure.legend(handles=[*handles, *reference_handles], labels=[*labels, *reference_labels],
                  loc="outside right center")
    axis.set_xlabel("Training step")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(axis="y")
    return figure


def kind_panels_figure(
    by_kind: pd.DataFrame,
    kinds: Sequence[str],
    *,
    references: Sequence[str] = (),
    names: Mapping[str, str] | None = None,
    kind_name: Callable[[str], str] = str,
    title: str = "",
    ylabel: str = "Share",
) -> Figure:
    """One panel per kind of `by_kind` (kinds x systems): the checkpoints' values against the training step, every
    reference system a horizontal line with its own dash pattern; each panel's y axis is zoomed on its own values."""
    if len(references) > len(REFERENCE_DASHES):
        raise ValueError(f"At most {len(REFERENCE_DASHES)} references, got {list(references)}")
    names = dict(names or {})
    present = [kind for kind in kinds if kind in by_kind.index]
    if not present:
        raise ValueError(f"None of {list(kinds)} is a row of the table")
    curve = checkpoint_rows(by_kind.T)
    rows = math.ceil(len(present) / KIND_PANEL_COLUMNS)
    figure, axes = plt.subplots(
        rows, KIND_PANEL_COLUMNS, sharex=True, squeeze=False, layout="constrained",
        figsize=(FIGURE_SIZE_IN[0], KIND_PANEL_HEIGHT_IN * rows),
    )
    shown = [reference for reference in references if reference in by_kind.columns]
    for axis, kind in zip(axes.flat, present):
        sns.lineplot(x=curve[STEP], y=curve[kind].astype(float), marker="o", markersize=3.5, color=CHECKPOINT_COLOR,
                     ax=axis)
        for dash, reference in zip(REFERENCE_DASHES, shown):
            value = by_kind.at[kind, reference]
            if not pd.isna(value):
                axis.axhline(value, color="black", linestyle=dash, linewidth=0.9)
        axis.set_title(kind_name(kind))
        axis.set_xlabel("Training step")
        axis.set_ylabel(ylabel if axis in axes[:, 0] else "")
        axis.grid(axis="y")
    for axis in list(axes.flat)[len(present):]:
        axis.set_visible(False)
    reference_handles, reference_labels = _reference_handles(shown, names)
    figure.legend(
        handles=[Line2D([], [], color=CHECKPOINT_COLOR, marker="o", markersize=3.5), *reference_handles],
        labels=["Checkpoints", *reference_labels], loc="outside lower center", ncol=1 + len(shown),
    )
    if title:
        figure.suptitle(title)
    return figure
