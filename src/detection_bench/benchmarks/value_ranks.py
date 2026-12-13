"""How concentrated a rewriter's pool of surrogate values is: the rank-frequency curve per PII kind.

Reads the same pooled counters as `variety` (the `radar.surrogates` sub-result of the span eval, outcomes
`regenerated` and `placeholder`), ranks the values of every (scrubber, kind) cell by the replaced spans they stand in
-- pooled over the benchmarks, whose documents never overlap -- and gives each rank its share of the cell's replaced
spans (`share`, the density drawn on the plot) together with the running total (`cumulative`). The benchmarks' own
values ranked the same way are the reference curve (`GOLD`): a natural pool whose leading value still carries mass,
against which a model that reuses the same hundred names everywhere stands out as a much flatter, higher head.

Both axes are logarithmic: a pool drawn from a large population is close to a straight Zipf line, while a pool of a
few stock values falls off a cliff once its values are exhausted. Cells with fewer than `MIN_CELL_SPANS` replaced
spans are dropped -- a curve over twenty spans says nothing about concentration.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..common.plot_utils import (
    FIGURE_SIZE_ONECOL_IN,
    FIGURE_SIZE_TWOCOL_IN,
    FIGURE_WIDTH_ICLR_IN,
)
from ..scrub_cost.pooling import REFERENCE_TAG
from .cost_frontier import colors
from .radar import SURROGATE_OUTCOMES
from .surrogate_outcomes import KIND_NAMES
from .validity import GOLD
from .variety import pooled_counters

SCRUBBER: Final = "scrubber"
LABEL: Final = "label"
RANK: Final = "rank"
VALUE: Final = "value"
SPANS: Final = "spans"
SHARE: Final = "share"
CUMULATIVE: Final = "cumulative"
TOTAL: Final = "n"
DISTINCT: Final = "distinct"
# The pooled cell: every kind's values counted together, one curve per system.
ALL_KINDS: Final = "all"
FRAME_COLUMNS: Final = (
    SCRUBBER,
    LABEL,
    RANK,
    VALUE,
    SPANS,
    SHARE,
    CUMULATIVE,
    TOTAL,
    DISTINCT,
)

TOP_RANKS: Final = 100
MIN_CELL_SPANS: Final = 50
GOLD_NAME: Final = "Ground Truth"

PANEL_COLUMNS: Final = 3
# The grid spans the given width; each row keeps this height, whatever the width.
PANEL_HEIGHT_IN: Final = FIGURE_SIZE_TWOCOL_IN[1] * 0.62

SINGLE_LEGEND_Y: Final = -0.17
# The legends sit under the panels, so the figure spends its full width on data; the key reads left to right in
# table order, wrapped into rows of three.
LEGEND_COLUMNS: Final = 3
LEGEND_STYLE: Final = {"loc": "outside lower center", "frameon": False, "handlelength": 3.0, "columnspacing": 1.2}
# The pooled figure is a little taller than the one-column default, so the legend rows below leave the panel its shape.
POOLED_HEIGHT_SCALE: Final = 1.35
# Thick lines, and a different dash pattern per system, so curves that overlap stay apart in print and in grey.
# Colours come from the paper teaser (`cost_frontier.colors`): PII-RADAR is red and drawn solid, so the benchmarks'
# own values (Ground Truth) are black with their own dash pattern.
LINE_WIDTH: Final = 1.8
LINE_STYLE: Final = {"linewidth": LINE_WIDTH, "solid_joinstyle": "round", "dash_capstyle": "round"}
OURS_DASH: Final = "-"
OTHER_DASHES: Final = (
    (0, (4, 1.5)),
    (0, (1, 1.2)),
    (0, (6, 1.5, 1, 1.5)),
    (0, (2, 1.5)),
    (0, (6, 1.5, 1, 1.5, 1, 1.5)),
)
GOLD_LINE_STYLE: Final = {"color": "black", "linewidth": LINE_WIDTH, "linestyle": (0, (8, 2))}
# Rank ticks that stay readable at panel width.
RANK_TICKS: Final = (1, 10, 100)

FIGURE_FORMATS: Final = ("pdf", "png")
PNG_DPI: Final = 300


# --- Frames -----------------------------------------------------------------------------------------------


def rank_rows(
    counter: Mapping[str, int], *, top: int = TOP_RANKS
) -> list[dict[str, object]]:
    """The `top` most frequent values of one cell: rank, value, spans, share, lift over an even pool, running share."""
    ranked = Counter(counter).most_common()
    total = sum(count for _, count in ranked)
    if total == 0:
        return []
    rows = []
    running = 0
    for rank, (value, spans) in enumerate(ranked[:top], start=1):
        running += spans
        rows.append(
            {
                RANK: rank,
                VALUE: value,
                SPANS: spans,
                SHARE: spans / total,
                CUMULATIVE: running / total,
                TOTAL: total,
                DISTINCT: len(ranked),
            }
        )
    return rows


def rank_frame(
    results: Iterable[Mapping[str, object]],
    kinds: Collection[str] | None = None,
    *,
    top: int = TOP_RANKS,
    outcomes: Sequence[str] = SURROGATE_OUTCOMES,
) -> pd.DataFrame:
    """One row per (scrubber, kind, rank): the surrogate at that rank, pooled over the benchmarks."""
    pooled, _docs = pooled_counters(results, outcomes)
    rows = [
        {SCRUBBER: scrubber, LABEL: label, **row}
        for (scrubber, label), counter in sorted(pooled.items())
        if kinds is None or label in kinds
        for row in rank_rows(counter, top=top)
    ]
    return pd.DataFrame(rows, columns=list(FRAME_COLUMNS))


def gold_rank_frame(
    gold_by_benchmark: Mapping[str, Mapping[str, Mapping[str, int]]],
    kinds: Collection[str] | None = None,
    *,
    top: int = TOP_RANKS,
) -> pd.DataFrame:
    """The benchmarks' own values (`variety.gold_counters(...).values`) ranked the same way, as the `GOLD` reference."""
    pooled: dict[str, Counter[str]] = {}
    for by_label in gold_by_benchmark.values():
        for label, counter in by_label.items():
            if kinds is None or label in kinds:
                pooled.setdefault(label, Counter()).update(counter)
    rows = [
        {SCRUBBER: GOLD, LABEL: label, **row}
        for label in sorted(pooled)
        for row in rank_rows(pooled[label], top=top)
    ]
    return pd.DataFrame(rows, columns=list(FRAME_COLUMNS))


def all_kinds_rank_frame(
    results: Iterable[Mapping[str, object]],
    kinds: Collection[str] | None = None,
    *,
    top: int = TOP_RANKS,
    outcomes: Sequence[str] = SURROGATE_OUTCOMES,
) -> pd.DataFrame:
    """One row per (scrubber, rank) with label `ALL_KINDS`: the values of every kind counted in one pool.

    A value that a system reuses across kinds (a placeholder token, say) is one entry of the pooled counter, so the
    pooled curve is not the average of the per-kind curves: it is the concentration of the system's output as a whole.
    """
    pooled, _docs = pooled_counters(results, outcomes)
    by_scrubber: dict[str, Counter[str]] = {}
    for (scrubber, label), counter in pooled.items():
        if kinds is None or label in kinds:
            by_scrubber.setdefault(scrubber, Counter()).update(counter)
    rows = [
        {SCRUBBER: scrubber, LABEL: ALL_KINDS, **row}
        for scrubber in sorted(by_scrubber)
        for row in rank_rows(by_scrubber[scrubber], top=top)
    ]
    return pd.DataFrame(rows, columns=list(FRAME_COLUMNS))


def gold_all_kinds_rank_frame(
    gold_by_benchmark: Mapping[str, Mapping[str, Mapping[str, int]]],
    kinds: Collection[str] | None = None,
    *,
    top: int = TOP_RANKS,
) -> pd.DataFrame:
    """The benchmarks' own values of every kind in one pool, as the `GOLD` reference of the pooled panel."""
    pooled: Counter[str] = Counter()
    for by_label in gold_by_benchmark.values():
        for label, counter in by_label.items():
            if kinds is None or label in kinds:
                pooled.update(counter)
    rows = [
        {SCRUBBER: GOLD, LABEL: ALL_KINDS, **row} for row in rank_rows(pooled, top=top)
    ]
    return pd.DataFrame(rows, columns=list(FRAME_COLUMNS))


def cell_totals(frame: pd.DataFrame) -> pd.DataFrame:
    """Per (scrubber, kind): the replaced spans of the cell, its distinct values and the mass of its top rank."""
    cells = frame.groupby([SCRUBBER, LABEL], sort=False).agg(
        **{
            TOTAL: (TOTAL, "first"),
            DISTINCT: (DISTINCT, "first"),
            "top1_share": (SHARE, "max"),
            "top100_share": (CUMULATIVE, "max"),
        }
    )
    return cells.reset_index()


def drawn(frame: pd.DataFrame, *, min_spans: int = MIN_CELL_SPANS) -> pd.DataFrame:
    """`frame` without the cells too small to read a concentration off."""
    return frame[frame[TOTAL] >= min_spans]


def panel_kinds(
    frame: pd.DataFrame, kinds: Sequence[str], *, min_spans: int = MIN_CELL_SPANS
) -> list[str]:
    """The kinds of `kinds`, in that order, that at least one system (other than the reference) draws a curve for."""
    systems = drawn(frame, min_spans=min_spans)
    systems = systems[systems[SCRUBBER] != GOLD]
    present = set(systems[LABEL])
    return [kind for kind in kinds if kind in present]


# --- Figure -----------------------------------------------------------------------------------------------


def line_styles(series: Sequence[str]) -> dict[str, dict[str, object]]:
    """Colour, width and dash pattern per system: PII-RADAR solid, the others one dash pattern each, gold black."""
    hues = colors(series)
    dashes = iter(OTHER_DASHES)
    styles = {}
    for scrubber in series:
        if scrubber == GOLD:
            styles[scrubber] = GOLD_LINE_STYLE
            continue
        if scrubber == REFERENCE_TAG:
            dash = OURS_DASH
        else:
            dash = next(dashes, None)
            if dash is None:
                raise ValueError(f"More systems than dash patterns ({len(OTHER_DASHES)}); add one to OTHER_DASHES.")
        styles[scrubber] = {"color": hues[scrubber], "linestyle": dash, **LINE_STYLE}
    return styles


def plot_rank_curves(
    frame: pd.DataFrame,
    *,
    kinds: Sequence[str],
    order: Sequence[str],
    names: Mapping[str, str],
    column: str = SHARE,
    min_spans: int = MIN_CELL_SPANS,
    ncols: int = PANEL_COLUMNS,
    top: int = TOP_RANKS,
    width_in: float = FIGURE_WIDTH_ICLR_IN,
) -> Figure:
    """One log-log panel per kind: the value at rank *k* against its share (or cumulative share) of the cell."""
    data = drawn(frame, min_spans=min_spans)
    panels = [kind for kind in kinds if kind in set(data[LABEL])]
    nrows = max(1, math.ceil(len(panels) / ncols))
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(width_in, PANEL_HEIGHT_IN * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    # Only the systems with a curve, so the dash patterns go to the systems actually drawn.
    present = set(data[SCRUBBER])
    series = [
        *(s for s in order if s in present),
        *(s for s in data[SCRUBBER].unique() if s not in order and s != GOLD),
        GOLD,
    ]
    style_by_scrubber = line_styles(series)
    for axis, kind in zip(axes.flat, panels, strict=False):
        panel = data[data[LABEL] == kind]
        for scrubber in series:
            curve = panel[panel[SCRUBBER] == scrubber].sort_values(RANK)
            if curve.empty:
                continue
            axis.plot(
                curve[RANK], curve[column], label=names.get(scrubber, scrubber), **style_by_scrubber[scrubber]
            )
        axis.set_title(KIND_NAMES.get(kind, kind), fontsize="small")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(1, top)
        axis.set_xticks(list(RANK_TICKS))
        axis.set_xticklabels([str(tick) for tick in RANK_TICKS])
        axis.grid(True, which="major", linewidth=0.3, alpha=0.6)
    for axis in axes.flat[len(panels) :]:
        axis.set_visible(False)
    # One label per axis for the whole grid and the legend beside it: constrained layout makes room for them at any
    # font size, where a label on every row and column and a pinned legend collide once the type grows.
    label_size = plt.rcParams["axes.labelsize"]
    figure.supylabel("Share of replacements" if column == SHARE else "Cumulative Share", fontsize=label_size)
    # The x label goes on the middle bottom panel rather than `supxlabel`: constrained layout stacks an axes label and
    # an outside legend, but lays a figure-level label over the legend.
    bottom = axes[(len(panels) - 1) // ncols]
    bottom[min(len(panels) - 1 - ((len(panels) - 1) // ncols) * ncols, ncols // 2)].set_xlabel(
        "Value rank", fontsize=label_size
    )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=min(len(labels), LEGEND_COLUMNS), **LEGEND_STYLE)
    return figure


def plot_pooled_curves(
    frame: pd.DataFrame,
    *,
    order: Sequence[str],
    names: Mapping[str, str],
    column: str = SHARE,
    min_spans: int = MIN_CELL_SPANS,
    top: int = TOP_RANKS,
) -> Figure:
    """One log-log panel over the `ALL_KINDS` rows: every kind's values pooled, one curve per system."""
    data = drawn(frame[frame[LABEL] == ALL_KINDS], min_spans=min_spans)
    width, height = FIGURE_SIZE_ONECOL_IN
    figure, axis = plt.subplots(
        figsize=(width, height * POOLED_HEIGHT_SCALE),
        layout="constrained",
    )
    # Only the systems with a curve, so the dash patterns go to the systems actually drawn.
    present = set(data[SCRUBBER])
    series = [
        *(s for s in order if s in present),
        *(s for s in data[SCRUBBER].unique() if s not in order and s != GOLD),
        GOLD,
    ]
    style_by_scrubber = line_styles(series)
    for scrubber in series:
        curve = data[data[SCRUBBER] == scrubber].sort_values(RANK)
        if curve.empty:
            continue
        axis.plot(
            curve[RANK], curve[column], label=names.get(scrubber, scrubber), **style_by_scrubber[scrubber]
        )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(1, top)
    axis.set_xticks(list(RANK_TICKS))
    axis.set_xticklabels([str(tick) for tick in RANK_TICKS])
    axis.grid(True, which="major", linewidth=0.3, alpha=0.6)
    axis.set_xlabel("Value rank")
    axis.set_ylabel("Share of replacements" if column == SHARE else "Cumulative Share")
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles, labels, ncol=min(len(labels), LEGEND_COLUMNS), fontsize="small", **LEGEND_STYLE
    )
    return figure


@dataclass(frozen=True)
class ValueRanks:
    """The long frame (per-kind rows plus the pooled `ALL_KINDS` rows), the per-cell summary and the figures.

    `density` and `cumulative` are the per-kind grids; `pooled` and `pooled_cumulative` are the single panel over
    every kind's values counted together.
    """

    frame: pd.DataFrame
    cells: pd.DataFrame
    density: Figure
    cumulative: Figure
    pooled: Figure
    pooled_cumulative: Figure


def build(
    results: Iterable[Mapping[str, object]],
    gold_by_benchmark: Mapping[str, Mapping[str, Mapping[str, int]]],
    *,
    kinds: Sequence[str],
    order: Sequence[str],
    names: Mapping[str, str],
    top: int = TOP_RANKS,
    min_cell_spans: int = MIN_CELL_SPANS,
    figure_width_in: float = FIGURE_WIDTH_ICLR_IN,
) -> ValueRanks:
    """Rank-frequency frames and figures for the rewriters over `kinds`, the benchmarks' values as the reference."""
    results = list(results)
    frame = pd.concat(
        [
            rank_frame(results, kinds, top=top),
            gold_rank_frame(gold_by_benchmark, kinds, top=top),
            all_kinds_rank_frame(results, kinds, top=top),
            gold_all_kinds_rank_frame(gold_by_benchmark, kinds, top=top),
        ],
        ignore_index=True,
    )
    shown = {**names, GOLD: GOLD_NAME}
    panels = panel_kinds(frame, kinds, min_spans=min_cell_spans)
    grids = [
        plot_rank_curves(
            frame,
            kinds=panels,
            order=order,
            names=shown,
            column=column,
            min_spans=min_cell_spans,
            top=top,
            width_in=figure_width_in,
        )
        for column in (
            SHARE,
            CUMULATIVE,
        )
    ]
    single = [
        plot_pooled_curves(
            frame,
            order=order,
            names=shown,
            column=column,
            min_spans=min_cell_spans,
            top=top,
        )
        for column in (
            SHARE,
            CUMULATIVE,
        )
    ]
    return ValueRanks(frame, cell_totals(frame), *grids, *single)


def write(ranks: ValueRanks, out_dir: Path, *, stem: str = "value_ranks") -> list[Path]:
    """The long frame, the per-cell summary and both figures (PDF + PNG) under `out_dir`; the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.csv", out_dir / f"{stem}_cells.csv"]
    ranks.frame.to_csv(paths[0], index=False)
    ranks.cells.to_csv(paths[1], index=False)
    figures = (
        ("density", ranks.density),
        ("cumulative", ranks.cumulative),
        ("all_density", ranks.pooled),
        ("all_cumulative", ranks.pooled_cumulative),
    )
    for suffix, figure in figures:
        for fmt in FIGURE_FORMATS:
            path = out_dir / f"{stem}_{suffix}.{fmt}"
            figure.savefig(
                path, bbox_inches="tight", dpi=PNG_DPI if fmt == "png" else None
            )
            paths.append(path)
    return paths
