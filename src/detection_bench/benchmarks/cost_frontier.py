"""What each system's recall costs: pooled throughput against the masking coverage of the masking tables.

Quality is read from the `replacement.full_population` frame the masking tables are built from, so every point sits on
the same evidence, category scope, population and coverage mode as the tables. It is **micro over the complete-gold
benchmarks** (Nemotron, 300k, REDACT), as `mask_coverage_sweep` pools its `complete_gold` row: averaging per-benchmark
rates would let spy_legal's few hundred documents outweigh Nemotron's hundred thousand, and SPY and Privasis annotate
one person per document, so their precision (and any F1 built on it) measures the annotation rather than the system.
Recall is pooled over the same three so that every number in a figure stands on one benchmark set.

One figure per quality metric -- span and token level, recall and F1: x is throughput (`scrub_cost.pooling`, one
process per A40 over the seven benchmarks) and y is the metric. The drawing follows the paper's teaser
(`radar.visualization`): the staircase is the Pareto frontier of the *prior* methods alone, the region it dominates is
shaded, and the reference is a red star named beside its point; the other systems are circles (masking) or diamonds
(rewriting) in the teaser's hue per method, one marker size for all, named in a legend under a Masking and a Rewriting
heading.

**Backends.** The generative baselines run on vLLM; Presidio, Piiranha and OPF have no generation loop for a backend to
change; PII-RADAR alone is still on the transformers path, so its point is the conservative one. The copy threshold is
deliberately not an axis: it is re-applied offline at no scrub cost, and its ablation lives in `mask_coverage_sweep`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..common.plot_utils import DEFAULT_PPI, FANCY_NAMES
from ..scrub_cost.pooling import (
    DEFAULT_RUNS,
    MASKER_TRACK,
    REFERENCE_TAG,
    ROWS,
    benchmark_characters,
    complaints_for,
    pool_runs,
    timing_for,
)
from . import mask_coverage
from .registry import SINGLE_PERSON_BENCHMARKS

# Panel labels, shortened: nine labels share a one-column panel. `FANCY_NAMES` leaves `openpipe` out, but the cost
# table reports it in both tracks (one generation rendered two ways), so a figure plotting both tells them apart.
DISPLAY_NAMES: Mapping[str, str] = MappingProxyType(
    {
        **FANCY_NAMES,
        "anonymizer_0_6b": "Anon. 0.6B",
        "anonymizer_4b": "Anon. 4B",
        "privasis_cleaner_replace": "Privasis 0.6B",
        "privasis_cleaner_4b_replace": "Privasis 4B",
        "openpipe": "OpenPipe mask",
        "openpipe_radar": "OpenPipe rewrite",
        REFERENCE_TAG: "PII-RADAR \n(ours)",
    }
)

EXCLUDED_BENCHMARKS: Final = frozenset(SINGLE_PERSON_BENCHMARKS)
BENCHMARKS_POOLED: Final = "benchmarks"

SCRUBBER: Final = "scrubber"
NAME: Final = "name"
TRACK: Final = "track"
SPEED: Final = "kchars_per_second"
SECONDS: Final = "seconds_per_document"
GPU_HOURS: Final = "gpu_hours_per_million"
DOMINATED_BY: Final = "dominated_by"
FRONTIER: Final = "frontier"
# On the frontier of the prior methods alone, the reference left out: the staircase the figures draw.
PRIOR_FRONTIER: Final = "prior_frontier"


@dataclass(frozen=True)
class Metric:
    """One figure's y axis: the score plotted, the precision reported beside it in the frames, and its label."""

    key: str
    score: str
    precision: str
    label: str


# The four figures; the columns are `mask_coverage.TABLE_METRICS`.
METRICS: tuple[Metric, ...] = (
    Metric("span_recall", "span_recall", "span_precision", "Span Recall"),
    Metric("span_f1", "span_f1", "span_precision", "Span F1"),
    Metric("token_recall", "token_recall", "token_precision", "Token Recall"),
    Metric("token_f1", "token_f1", "token_precision", "Token F1"),
)
# Every column a figure may read, so `frontier_points` carries them all and each figure picks its pair.
QUALITY_COLUMNS: Final = tuple(
    dict.fromkeys(column for metric in METRICS for column in (metric.score, metric.precision))
)

# The notebook drops `figure.dpi` to 100, which would blur the alpha patch of the dominated region; these figures keep
# the paper dpi regardless.
PNG_DPI: Final = DEFAULT_PPI
# Marker area in points squared, the same for every system. `Line2D` takes a diameter where `scatter` takes an area,
# so the legend swatch is the square root of this and matches the plotted marker exactly.
MARKER_AREA_PT2: Final = 49.0
LEGEND_MARKER_PT: Final = MARKER_AREA_PT2**0.5
# The reference's star is drawn larger, as the teaser draws it (2.3x the marker diameter).
STAR_AREA_PT2: Final = MARKER_AREA_PT2 * 2.3**2
MASKER_MARKER: Final = "o"
REWRITER_MARKER: Final = "D"
STAR_MARKER: Final = "*"
# The teaser's hues (`radar.visualization.methods.METHOD_COLORS` and `style.COLORS[2]`), so a method keeps one hue
# across the paper's figures. Both OpenPipe rows share a hue and are told apart by shape; any other method is grey.
OURS_COLOR: Final = "#CE123E"
OTHER_COLOR: Final = "0.6"
TEASER_COLOR_BY_SCRUBBER: Mapping[str, str] = MappingProxyType(
    {
        "privacy_filter": "#009E73",
        "openpipe": "#0072B2",
        "openpipe_radar": "#0072B2",
        "piiranha": "#8E6BBE",
        "presidio_t07": "#7F7F7F",
        "anonymizer_4b": "#8C564B",
        "privasis_cleaner_replace": "#F2C12E",
        "privasis_cleaner_4b_replace": "#B07D00",
    }
)
# Drawn translucent, so the solid star stays in front.
POINT_ALPHA: Final = 0.75
FRONTIER_LABEL: Final = "Prior-work frontier"
MASKING_HEADING: Final = "Masking"
REWRITING_HEADING: Final = "Rewriting"
# The teaser leaves two blank rows between the kinds; each spacer needs its own label (one more space per row), since
# a legend keyed by text would otherwise fold them into one.
LEGEND_GAP_ROWS: Final = 2
FONT_SIZE: Final = 8.0
# The teaser's panel: 340 TeX points wide, 2.3 inches tall, the legend on the right.
FIGSIZE_IN: Final = (340 / 72.27, 2.3)


def colors(order: Sequence[str], *, reference: str = REFERENCE_TAG) -> dict[str, str]:
    """The teaser's hue per system (`TEASER_COLOR_BY_SCRUBBER`), the reference red, anything else grey."""
    return {
        scrubber: OURS_COLOR if scrubber == reference else TEASER_COLOR_BY_SCRUBBER.get(scrubber, OTHER_COLOR)
        for scrubber in order
    }


def quality(
    frame: pd.DataFrame, *, mode: str = "strict", excluded: Collection[str] = EXCLUDED_BENCHMARKS
) -> pd.DataFrame:
    """Micro precision, recall and F1 per scrubber, pooled over the complete-gold benchmarks of the masking frame.

    `frame` is the `replacement.full_population` frame behind the masking tables. Its `POOLED_COUNTS` are summed per
    scrubber and turned into rates once, as `mask_coverage._pooled_scores` does for the tables' last column group.
    `mode` picks the recall the tables print (`strict` or `overlap`). A scrubber missing one of the pooled benchmarks
    has no comparable total and is left out.
    """
    if not frame["scoring_policy"].eq(mask_coverage.POLICY).all():
        raise ValueError("the cost frontier reads mask coverage frames only")
    kept = frame[~frame["benchmark"].isin(frozenset(excluded))]
    if kept.duplicated(["benchmark", SCRUBBER]).any():
        raise ValueError("duplicate (benchmark, scrubber) rows in the masking frame")
    benchmarks = set(kept["benchmark"])
    counts = kept.groupby(SCRUBBER)[list(mask_coverage.POOLED_COUNTS)].sum()
    complete = kept.groupby(SCRUBBER)["benchmark"].agg(lambda names: set(names) == benchmarks)
    strictness = mask_coverage.MODES[mode]
    records = []
    for scrubber, row in counts.iterrows():
        if not complete[scrubber]:
            continue
        pooled = mask_coverage.rates(row.to_dict())
        scores = {}
        for level in mask_coverage.LEVELS:
            precision, recall = pooled[f"{level}_precision"], pooled[f"{level}_{strictness}_recall"]
            scores |= {
                f"{level}_precision": precision,
                f"{level}_recall": recall,
                f"{level}_f1": mask_coverage.f1(precision, recall),
            }
        records.append({SCRUBBER: scrubber, **scores, BENCHMARKS_POOLED: len(benchmarks)})
    return pd.DataFrame(records, columns=[SCRUBBER, *mask_coverage.TABLE_METRICS, BENCHMARKS_POOLED])


def frontier_points(scored: pd.DataFrame, names: Mapping[str, str] = DISPLAY_NAMES) -> tuple[pd.DataFrame, list[str]]:
    """One row per costed system: its throughput and every quality column the figures read, and the complaints.

    A rate measured on a card shared with other processes, or over fewer than the seven benchmarks, is not comparable
    and is dropped, as the cost table drops it; so is a tag timed but not scored by the masking tables (`scored`, a
    `quality` frame), with a complaint rather than silently.
    """
    chars_by_benchmark, _documents, _characters = benchmark_characters()
    # A row that borrows another tag's measurement needs that tag's runs pooled too.
    tags = frozenset(row.tag for row in ROWS) | frozenset(
        row.shares_timing_with for row in ROWS if row.shares_timing_with
    )
    pooled_by_tag = pool_runs(DEFAULT_RUNS, chars_by_benchmark, tags=tags)
    scored = scored.set_index(SCRUBBER)
    records, dropped, unscored = [], [], []
    for row in ROWS:
        pooled = timing_for(row, pooled_by_tag)
        complaints = ["no benchmark runs"] if pooled is None else complaints_for(pooled)
        if complaints:
            dropped.append(f"{row.tag}: {'; '.join(complaints)}")
            continue
        if row.tag not in scored.index:
            unscored.append(f"{row.tag}: timed but not scored by the masking tables")
            continue
        records.append(
            {
                SCRUBBER: row.tag,
                NAME: names.get(row.tag, row.tag),
                TRACK: row.track,
                SPEED: pooled.kchars_per_second,
                SECONDS: pooled.seconds_per_document,
                GPU_HOURS: pooled.gpu_hours_per_million,
                **{column: float(scored.loc[row.tag, column]) for column in QUALITY_COLUMNS},
            }
        )
    frame = pd.DataFrame(records).sort_values(SPEED, ascending=False).reset_index(drop=True)
    return frame, dropped + unscored


def _pareto(points: pd.DataFrame, metric: Metric) -> list[int]:
    """How many of `points` beat each one on speed and score at once (the ordinary Pareto rule, ties kept)."""
    speed, score = points[SPEED], points[metric.score]
    return [
        int(((speed >= s) & (score >= v) & ((speed > s) | (score > v))).sum())
        for s, v in zip(speed, score)
    ]


def with_dominance(points: pd.DataFrame, metric: Metric, *, reference: str = REFERENCE_TAG) -> pd.DataFrame:
    """`frontier`, `dominated_by` and `prior_frontier` for one metric.

    `dominated_by` counts who beats each point on speed and score at once, and `frontier` is where that count is zero,
    which leaves ties on the frontier together. `prior_frontier` applies the same rule among the prior methods alone --
    all but `reference` -- which is the staircase the figure draws.
    """
    dominated_by = _pareto(points, metric)
    prior = points[SCRUBBER] != reference
    on_prior_front = pd.Series(False, index=points.index)
    on_prior_front[prior] = [count == 0 for count in _pareto(points[prior], metric)]
    return points.assign(
        **{
            DOMINATED_BY: dominated_by,
            FRONTIER: [count == 0 for count in dominated_by],
            PRIOR_FRONTIER: on_prior_front.to_list(),
        }
    )


def frontier_steps(
    front: pd.DataFrame, metric: Metric, *, left: float, bottom: float
) -> tuple[list[float], list[float]]:
    """The staircase no prior method gets past on both axes, from the left edge at the best score down to `bottom` at
    the fastest point of the prior frontier `front`."""
    ordered = front.sort_values(SPEED)
    speeds, scores = list(ordered[SPEED]), list(ordered[metric.score])
    xs, ys = [left], [scores[0]]
    for index, speed in enumerate(speeds):
        xs += [speed, speed]
        ys += [scores[index], scores[index + 1] if index + 1 < len(scores) else bottom]
    return xs, ys


def masks(track: str) -> bool:
    """Whether a system masks what it detects; the reference row carries no track and rewrites."""
    return track == MASKER_TRACK


def marker_for(track: str) -> str:
    """The marker a track is drawn with; the legend reuses it so a swatch is the system's own point."""
    return MASKER_MARKER if masks(track) else REWRITER_MARKER


def legend_handles(points: pd.DataFrame, hues: Mapping[str, str], *, reference: str = REFERENCE_TAG) -> list[Line2D]:
    """The prior methods by name under a Masking and a Rewriting heading (an empty handle the figure sets bold),
    `LEGEND_GAP_ROWS` blank handles between the kinds; the reference is named beside its star instead."""
    handles: list[Line2D] = []
    prior = points[points[SCRUBBER] != reference]
    for heading, masking in ((MASKING_HEADING, True), (REWRITING_HEADING, False)):
        kind = prior[prior[TRACK].map(masks) == masking]
        if kind.empty:
            continue
        if handles:
            handles.extend(Line2D([], [], linestyle="none", label=" " * row) for row in range(1, LEGEND_GAP_ROWS + 1))
        handles.append(Line2D([], [], linestyle="none", label=heading))
        for _index, row in kind.sort_values(NAME, key=lambda names: names.str.casefold()).iterrows():
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker=marker_for(row[TRACK]),
                    color=hues.get(row[SCRUBBER]),
                    markersize=LEGEND_MARKER_PT,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    alpha=POINT_ALPHA,
                    label=row[NAME],
                )
            )
    return handles


def cost_frontier_figure(
    points: pd.DataFrame,
    metric: Metric,
    *,
    reference: str = REFERENCE_TAG,
    hues: Mapping[str, str] | None = None,
) -> Figure:
    """One metric's panel at the teaser's size: throughput against `metric`, the prior methods' frontier shaded, the
    reference a red star, the legend of prior methods to the right."""
    hues = hues or colors(list(points[SCRUBBER]), reference=reference)
    marked = with_dominance(points, metric, reference=reference)
    figure, ax = plt.subplots(figsize=FIGSIZE_IN, dpi=PNG_DPI, layout="constrained")
    for _index, point in marked.iterrows():
        ours = point[SCRUBBER] == reference
        ax.scatter(
            point[SPEED],
            point[metric.score],
            s=STAR_AREA_PT2 if ours else MARKER_AREA_PT2,
            color=hues.get(point[SCRUBBER]),
            marker=STAR_MARKER if ours else marker_for(point[TRACK]),
            edgecolor="white",
            linewidth=0.5 if ours else 0.6,
            alpha=1.0 if ours else POINT_ALPHA,
            zorder=5 if ours else 3,
        )
        if ours:
            # The star's name sits left of it, right-aligned, as the teaser places `radar_final`.
            ax.annotate(
                point[NAME],
                (point[SPEED], point[metric.score]),
                xytext=(-11, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                color=OURS_COLOR,
                fontweight="bold",
                fontsize=FONT_SIZE + 1,
            )
    ax.set_xscale("log")
    # Slack around the data, so no marker is drawn half off the edge; the y floor spends the height on the range the
    # systems occupy.
    ax.margins(0.10, 0.10)
    ax.set_ylim(0.5, 1.05)
    # The staircase runs to the panel's edges, so it is drawn once the points, the log scale and the margins have
    # settled the limits, and those limits are pinned again after it (a fill re-enables autoscaling).
    front = marked.loc[marked[PRIOR_FRONTIER]]
    if not front.empty:
        (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
        xs, ys = frontier_steps(front, metric, left=left, bottom=bottom)
        ax.plot(xs, ys, zorder=2, color="0.45", linewidth=1.0, linestyle=(0, (3, 2)))
        ax.fill_between(xs, bottom, ys, color="0.88", linewidth=0, zorder=0)
        ax.annotate(
            FRONTIER_LABEL,
            (left, ys[0]),
            xytext=(3, 2),
            textcoords="offset points",
            ha="left",
            va="bottom",
            color="0.4",
            fontsize=FONT_SIZE - 1,
            style="italic",
        )
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
    ax.set_xlabel("Throughput [kchars / s]", fontsize=FONT_SIZE + 1)
    ax.set_ylabel(metric.label, fontsize=FONT_SIZE + 1)
    ax.tick_params(which="both", labelsize=FONT_SIZE)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    # The teaser's legend spacing (`radar.visualization.panels.legend`): tight rows, and a wider gap to the panel.
    legend = figure.legend(
        handles=legend_handles(points, hues, reference=reference),
        loc="outside right center",
        frameon=False,
        fontsize=FONT_SIZE,
        handletextpad=0.3,
        labelspacing=0.35,
        borderaxespad=1.0,
        borderpad=0.1,
    )
    for text in legend.get_texts():
        if text.get_text() in (MASKING_HEADING, REWRITING_HEADING):
            text.set_fontweight("bold")
    return figure


@dataclass(frozen=True)
class CostFrontier:
    """Everything the figures are made of, so a notebook can read the numbers they draw."""

    points: pd.DataFrame
    figures: Mapping[str, Figure]
    marked: Mapping[str, pd.DataFrame]
    dropped: tuple[str, ...]


def build(*, scored: pd.DataFrame, names: Mapping[str, str] = DISPLAY_NAMES) -> CostFrontier:
    """The joined points and one figure per metric, all sharing the project's hue per system; `scored` is a
    `quality` frame (the notebook builds it from the masking tables' own frame)."""
    points, dropped = frontier_points(scored, names)
    hues = colors(list(points[SCRUBBER]))
    return CostFrontier(
        points=points,
        figures={metric.key: cost_frontier_figure(points, metric, hues=hues) for metric in METRICS},
        marked={metric.key: with_dominance(points, metric) for metric in METRICS},
        dropped=tuple(dropped),
    )


def write(frontier: CostFrontier, out_dir: Path, *, stem: str = "cost_frontier") -> list[Path]:
    """The points (with each metric's dominance) and every figure as PDF and PNG; the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table = frontier.points.copy()
    for key, marked in frontier.marked.items():
        table[f"{FRONTIER}_{key}"] = marked[FRONTIER]
        table[f"{DOMINATED_BY}_{key}"] = marked[DOMINATED_BY]
        table[f"{PRIOR_FRONTIER}_{key}"] = marked[PRIOR_FRONTIER]
    paths = [out_dir / f"{stem}_points.csv"]
    table.to_csv(paths[0], index=False)
    for key, figure in frontier.figures.items():
        for fmt in ("pdf", "png"):
            path = out_dir / f"{stem}_{key}.{fmt}"
            figure.savefig(path, bbox_inches="tight", dpi=PNG_DPI)
            paths.append(path)
    return paths
