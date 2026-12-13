"""What each system's recall costs: pooled throughput against the masking coverage of the masking tables.

Quality is read from the `replacement.full_population` frame the masking tables are built from (the notebook passes
it directly; `outputs/detection_bench/benchmark_masking_metrics.csv` is its export), so every point sits on the same evidence, category
scope, population and coverage mode as the tables. It is **micro over the complete-gold benchmarks** (Nemotron,
300k, REDACT): counts are summed and the rate taken once, as `mask_coverage_sweep` pools its `complete_gold` row.
Two reasons, and they are the same two that
decided that row. Averaging per-benchmark rates lets spy_legal's few hundred documents outweigh Nemotron's
hundred thousand; and SPY and Privasis annotate one person per document, so the PII their gold never names scores
as a false positive -- their precision measures the annotation rather than the system, and an F1 built on it
measures nothing at all. Recall alone would survive those benchmarks, but it is pooled over the same three so
that every number in a figure stands on one benchmark set.

One figure per quality metric -- span and token level, recall and F1 -- each a single panel: x is throughput
(`scrub_cost.pooling`, one process per A40 over the same seven benchmarks, a card shared by concurrent processes
counted once) and y is the metric. Systems are named in a legend rather than beside their points: nine labels do
not fit a one-column panel without leader lines, and the key is then identical across the four figures.

Every marker is the same size. An earlier version scaled the area by precision, but seven of the nine systems sit
between 0.45 and 0.53 there, a spread no reader can decode; the F1 figures are what tell you whether a recall was
bought by masking everything in sight, which is the job that encoding was doing badly.

The drawing follows the paper's teaser (this repository's `radar.visualization`): the staircase is the
Pareto frontier on (speed up, metric up) of the *prior* methods alone -- every system but the reference -- and the
region it dominates is shaded, so the reference, a red star named beside its point, reads as inside or outside
what prior work already reaches. The other systems are circles (masking) or diamonds (rewriting) in the teaser's
hue per method, named in a legend beside the panel under a Masking and a Rewriting heading.

**Backends.** The speed axis reads every system at the best implementation it has. The generative baselines
(Anonymizer, Privasis Cleaner, OpenPipe) run on vLLM; Presidio, Piiranha and OPF have no generation loop for a
backend to change; PII-RADAR alone is still on the transformers path -- the same route that made Privasis Cleaner
0.6B look slower than its own 4B until it was re-timed, worth about 16.8x there. PII-RADAR's point is therefore the
conservative one: a vLLM implementation could only move it right, and none of the systems it already dominates
would move at all. OpenPipe is the one row to treat gently -- its re-timing covers 70,863 of the 172,034
documents and pools naively, which flatters it by roughly half a kchar/s -- but it is dominated either way.

The copy threshold is deliberately not an axis here. `pii_detect.radar` stores P(copy) for every source token, so
any threshold is re-applied offline, so PII-RADAR's quality here is the masking tables' (their gate threshold) while
its speed is the timed run's; a sweep over the threshold would stack on one vertical line. The threshold ablation
lives in `mask_coverage_sweep`, where the axes are what it actually trades.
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

from ..common.paths import OUTPUTS_DIR
from ..common.plot_utils import (
    DEFAULT_PPI,
    FANCY_NAMES,
)
from ..scrub_cost.pooling import (
    DEFAULT_RUNS,
    REFERENCE_TAG,
    ROWS,
    Pooled,
    Row,
    benchmark_characters,
    complaints_for,
    pool_runs,
    timing_for,
)
from . import mask_coverage
from .registry import SINGLE_PERSON_BENCHMARKS

# Panel labels, shortened as the extraction figures shorten theirs: nine labels share a one-column panel, and
# `Privasis Cleaner 0.6B` spans a third of it. `FANCY_NAMES` is the project's allowlist and leaves `openpipe`
# out, but the cost table reports it in both tracks -- one generation rendered two ways -- so a figure that plots
# both has to tell them apart.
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

# The masking tables' frame as the notebook exports it; a CLI run without the frame in hand reads this.
MASKING_METRICS: Final = OUTPUTS_DIR / "benchmark_masking_metrics.csv"
# Precision and F1 are pooled over the complete-gold benchmarks alone. SPY and Privasis annotate one person per
# document, so the PII their gold never names scores as a false positive: their precision measures the annotation,
# not the system, and an F1 built on it measures nothing. This is the rule `mask_coverage_sweep` already applies to
# its pooled row, and recall is dropped with them only to keep one benchmark set behind every number in a figure.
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
MASKER_TRACK: Final = "Maskers"


@dataclass(frozen=True)
class Metric:
    """One figure's y axis: the score plotted, the precision reported beside it in the frames, and its label."""

    key: str
    score: str
    precision: str
    label: str


# The four figures. Span and token are the two units the eval counts in; recall is the safety number and F1 the
# one that will not let a system buy recall by masking everything. The columns are `mask_coverage.TABLE_METRICS`.
METRICS: tuple[Metric, ...] = (
    Metric("span_recall", "span_recall", "span_precision", "Span Recall"),
    Metric("span_f1", "span_f1", "span_precision", "Span F1"),
    Metric("token_recall", "token_recall", "token_precision", "Token Recall"),
    Metric("token_f1", "token_f1", "token_precision", "Token F1"),
)
METRIC_BY_KEY: Mapping[str, Metric] = MappingProxyType(
    {metric.key: metric for metric in METRICS}
)
# Every column a figure may read, so `frontier_points` carries them all and each figure picks its pair.
QUALITY_COLUMNS: Final = tuple(
    dict.fromkeys(
        [column for metric in METRICS for column in (metric.score, metric.precision)]
    )
)

FIGURE_FORMATS: Final = ("pdf", "png")
# The notebook drops `figure.dpi` to 100 so inline plots stay small. An alpha patch (the dominated rectangle)
# is rasterized at that dpi, so the gray region -- and the whole notebook PNG -- looks blurred. These figures
# keep the paper dpi regardless.
PNG_DPI: Final = DEFAULT_PPI
# Marker area in points squared, the same for every system. `Line2D` takes a diameter where `scatter` takes an
# area, so the legend swatch is the square root of this and matches the plotted marker exactly.
MARKER_AREA_PT2: Final = 49.0
LEGEND_MARKER_PT: Final = MARKER_AREA_PT2**0.5
# The reference's star is drawn larger, as the teaser draws it (2.3x the marker diameter).
STAR_AREA_PT2: Final = MARKER_AREA_PT2 * 2.3**2
# Slack around the data, so no marker is drawn half off the edge of the panel.
AXES_MARGIN: Final = (0.10, 0.10)
# Scores live in [0, 1]. The floor is 0.5 so the panel spends its height on the range the systems actually occupy.
Y_LIM: Final = (0.5, 1.05)
MASKER_MARKER: Final = "o"
REWRITER_MARKER: Final = "D"
STAR_MARKER: Final = "*"
# The teaser's encodings (`radar.visualization.methods.METHOD_COLORS` and `style.COLORS[2]`), keyed by
# the scrubber tags, so a method keeps one hue across the paper's figures. Both OpenPipe rows share a hue and are
# told apart by shape, as there; a method the teaser does not draw is grey.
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
FRONTIER_LINE: Mapping[str, object] = MappingProxyType(
    {"color": "0.45", "linewidth": 1.0, "linestyle": (0, (3, 2))}
)
DOMINATED_FACE: Final = "0.88"
FRONTIER_LABEL: Final = "Prior-work frontier"
MASKING_HEADING: Final = "Masking"
REWRITING_HEADING: Final = "Rewriting"
# The teaser leaves two blank rows between the kinds. Each spacer needs its own label (one more space per row),
# since a legend keyed by text would otherwise fold them into one.
LEGEND_GAP_ROWS: Final = 2
# The teaser's legend spacing (`radar.visualization.panels.legend`, `legend: right`): tight rows, and a wider gap to the panel.
LEGEND_SPACING: Mapping[str, float] = MappingProxyType(
    {"handletextpad": 0.3, "labelspacing": 0.35, "borderaxespad": 1.0, "borderpad": 0.1}
)
# The star's name sits this many points left of it, right-aligned, as the teaser places `radar_final`.
OURS_LABEL_OFFSET_PT: Final = (-11, 0)
FONT_SIZE: Final = 8.0
# Axis labels and ticks are set here rather than inherited from the rc style (8 / 7 pt), so they scale with FONT_SIZE.
AXIS_LABEL_FONT_SIZE: Final = FONT_SIZE + 1
TICK_FONT_SIZE: Final = FONT_SIZE
# The teaser's panel: 340 TeX points wide, 2.3 inches tall, the legend on the right.
FIGSIZE_IN: Final = (340 / 72.27, 2.3)


def colors(order: Sequence[str], *, reference: str = REFERENCE_TAG) -> dict[str, str]:
    """The teaser's hue per system (`TEASER_COLOR_BY_SCRUBBER`), the reference red, anything else grey."""
    return {
        scrubber: (
            OURS_COLOR
            if scrubber == reference
            else TEASER_COLOR_BY_SCRUBBER.get(scrubber, OTHER_COLOR)
        )
        for scrubber in order
    }


def speeds(
    runs: Path = DEFAULT_RUNS, *, rows: Sequence[Row] = ROWS, strict: bool = True
) -> tuple[dict[str, Pooled], list[str]]:
    """Each reported tag's pooled throughput, and the complaints about the ones left out.

    `strict` keeps the guard the cost table applies: a rate measured on a card shared with other processes, or
    over fewer than the seven benchmarks, is not comparable with the rest and is dropped rather than plotted.
    """
    chars_by_benchmark, _documents, _characters = benchmark_characters()
    # A row that borrows another tag's measurement needs that tag's runs pooled too.
    tags = frozenset(row.tag for row in rows) | frozenset(
        row.shares_timing_with for row in rows if row.shares_timing_with
    )
    pooled_by_tag = pool_runs(runs, chars_by_benchmark, tags=tags)
    kept: dict[str, Pooled] = {}
    dropped: list[str] = []
    for row in rows:
        pooled = timing_for(row, pooled_by_tag)
        if pooled is None:
            dropped.append(f"{row.tag}: no benchmark runs")
            continue
        complaints = complaints_for(pooled)
        if complaints and strict:
            dropped.append(f"{row.tag}: {'; '.join(complaints)}")
            continue
        kept[row.tag] = pooled
    return kept, dropped


def quality(
    frame: pd.DataFrame | Path = MASKING_METRICS,
    *,
    mode: str = "strict",
    excluded: Collection[str] = EXCLUDED_BENCHMARKS,
) -> pd.DataFrame:
    """Micro precision, recall and F1 per scrubber, pooled over the complete-gold benchmarks of the masking frame.

    `frame` is the `replacement.full_population` frame behind the masking tables, or the path of its CSV export.
    Its `POOLED_COUNTS` are summed per scrubber and turned into rates once, as `mask_coverage._pooled_scores`
    does for the tables' last column group -- not the mean of per-benchmark rates, which would let spy_legal's few
    hundred documents outweigh Nemotron's hundred thousand, and which for F1 averages numbers that are each a
    harmonic mean of something else. `mode` picks the recall the tables print (`strict` or `overlap`). A scrubber
    missing one of the pooled benchmarks has no comparable total and is left out.
    """
    if isinstance(frame, Path):
        if not frame.exists():
            raise FileNotFoundError(
                f"{frame} is missing; execute the masking notebook first"
            )
        frame = pd.read_csv(frame)
    if mode not in mask_coverage.MODES:
        raise ValueError("mode must be strict or overlap")
    missing = {
        "benchmark",
        SCRUBBER,
        "scoring_policy",
        *mask_coverage.POOLED_COUNTS,
    } - set(frame.columns)
    if missing:
        raise ValueError(
            f"the masking frame lacks {sorted(missing)}; re-run the masking notebook"
        )
    if not frame["scoring_policy"].eq(mask_coverage.POLICY).all():
        raise ValueError("the cost frontier reads mask coverage frames only")
    kept = frame[~frame["benchmark"].isin(frozenset(excluded))]
    if kept.empty:
        raise ValueError(
            f"every benchmark in the masking frame is excluded: {sorted(excluded)}"
        )
    if kept.duplicated(["benchmark", SCRUBBER]).any():
        raise ValueError("duplicate (benchmark, scrubber) rows in the masking frame")
    benchmarks = set(kept["benchmark"])
    counts = kept.groupby(SCRUBBER)[list(mask_coverage.POOLED_COUNTS)].sum()
    complete = kept.groupby(SCRUBBER)["benchmark"].agg(
        lambda names: set(names) == benchmarks
    )
    strictness = mask_coverage.MODES[mode]
    records = []
    for scrubber, row in counts.iterrows():
        if not complete[scrubber]:
            continue
        pooled = mask_coverage.rates(row.to_dict())
        scores = {
            f"{level}_precision": pooled[f"{level}_precision"]
            for level in mask_coverage.LEVELS
        }
        scores.update(
            {
                f"{level}_recall": pooled[f"{level}_{strictness}_recall"]
                for level in mask_coverage.LEVELS
            }
        )
        scores.update(
            {
                f"{level}_f1": mask_coverage.f1(
                    scores[f"{level}_precision"], scores[f"{level}_recall"]
                )
                for level in mask_coverage.LEVELS
            }
        )
        records.append(
            {SCRUBBER: scrubber, **scores, BENCHMARKS_POOLED: len(benchmarks)}
        )
    return pd.DataFrame(
        records, columns=[SCRUBBER, *mask_coverage.TABLE_METRICS, BENCHMARKS_POOLED]
    )


def frontier_points(
    *,
    runs: Path = DEFAULT_RUNS,
    rows: Sequence[Row] = ROWS,
    names: Mapping[str, str] = DISPLAY_NAMES,
    strict: bool = True,
    scored: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """One row per costed system: its throughput and every quality column the figures read.

    `scored` is a `quality` frame; without one the exported masking frame is read. A tag with a measurement but no
    scored quality (a system the masking tables leave out, or one missing a pooled benchmark) is dropped with a
    complaint rather than silently lost -- the failure the cost table's own docstring describes, which is how a
    system went missing from it unnoticed.
    """
    pooled_by_tag, dropped = speeds(runs, rows=rows, strict=strict)
    scored = (quality() if scored is None else scored).set_index(SCRUBBER)
    track_by_tag = {row.tag: row.track for row in rows}
    records = []
    for tag, pooled in pooled_by_tag.items():
        if tag not in scored.index:
            dropped.append(f"{tag}: timed but not scored by the masking tables")
            continue
        row = scored.loc[tag]
        records.append(
            {
                SCRUBBER: tag,
                NAME: names.get(tag, tag),
                TRACK: track_by_tag.get(tag, ""),
                SPEED: pooled.kchars_per_second,
                SECONDS: pooled.seconds_per_document,
                GPU_HOURS: pooled.gpu_hours_per_million,
                **{column: float(row[column]) for column in QUALITY_COLUMNS},
            }
        )
    frame = (
        pd.DataFrame(records).sort_values(SPEED, ascending=False).reset_index(drop=True)
    )
    return frame, dropped


def _pareto(points: pd.DataFrame, metric: Metric) -> list[int]:
    """How many of `points` beat each one on speed and score at once (the ordinary Pareto rule, ties kept)."""
    return [
        len(
            points[
                (points[SPEED] >= point[SPEED])
                & (points[metric.score] >= point[metric.score])
                & (
                    (points[SPEED] > point[SPEED])
                    | (points[metric.score] > point[metric.score])
                )
            ]
        )
        for _index, point in points.iterrows()
    ]


def with_dominance(
    points: pd.DataFrame, metric: Metric, *, reference: str = REFERENCE_TAG
) -> pd.DataFrame:
    """`frontier`, `dominated_by` and `prior_frontier` for one metric.

    `dominated_by` counts who beats each point on speed and score at once among every system, and `frontier` is
    where that count is zero, which leaves ties on the frontier together. `prior_frontier` applies the same rule
    among the prior methods alone -- all but `reference` -- which is the staircase the figure draws; the reference
    itself is never on it.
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
    """The staircase no prior method gets past on both axes, from the left edge down to `bottom`.

    `front` is the prior frontier; sorted by speed its scores fall, so the line runs from the left edge at the
    best score, steps down at each point and drops to `bottom` at the fastest one. Everything below it is
    dominated by some prior method.
    """
    ordered = front.sort_values(SPEED)
    speeds_, scores = list(ordered[SPEED]), list(ordered[metric.score])
    xs, ys = [left], [scores[0]]
    for index, speed in enumerate(speeds_):
        xs += [speed, speed]
        ys += [scores[index], scores[index + 1] if index + 1 < len(scores) else bottom]
    return xs, ys


def dominated_by_tag(points: pd.DataFrame, tag: str, metric: Metric) -> pd.DataFrame:
    """The systems the given one beats on both axes at once: the shaded rectangle's contents."""
    reference = points.loc[points[SCRUBBER] == tag]
    if reference.empty:
        return points.iloc[:0]
    speed, score = float(reference[SPEED].iloc[0]), float(
        reference[metric.score].iloc[0]
    )
    return points[
        (points[SCRUBBER] != tag)
        & (points[SPEED] <= speed)
        & (points[metric.score] <= score)
    ]


def masks(track: str) -> bool:
    """Whether a system masks what it detects; the reference row carries no track and rewrites."""
    return track == MASKER_TRACK


def marker_for(track: str) -> str:
    """The marker a track is drawn with; the legend reuses it so a swatch is the system's own point."""
    return MASKER_MARKER if masks(track) else REWRITER_MARKER


def legend_handles(
    points: pd.DataFrame, hues: Mapping[str, str], *, reference: str = REFERENCE_TAG
) -> list[Line2D]:
    """The prior methods under a Masking and a Rewriting heading, each kind by name; the reference is named beside
    its star instead.

    Each handle carries the system's hue and its track's marker, so the key is read off the same ink the panel
    draws. A heading is an empty handle whose label the figure sets bold, and `LEGEND_GAP_ROWS` blank handles
    separate the kinds.
    """
    handles: list[Line2D] = []
    prior = points[points[SCRUBBER] != reference]
    for heading, masking in ((MASKING_HEADING, True), (REWRITING_HEADING, False)):
        kind = prior[prior[TRACK].map(masks) == masking]
        if kind.empty:
            continue
        if handles:
            handles.extend(
                Line2D([], [], linestyle="none", label=" " * row)
                for row in range(1, LEGEND_GAP_ROWS + 1)
            )
        handles.append(Line2D([], [], linestyle="none", label=heading))
        for _index, row in kind.sort_values(
            NAME, key=lambda names: names.str.casefold()
        ).iterrows():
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


def plot_cost_frontier(
    points: pd.DataFrame,
    metric: Metric,
    ax: plt.Axes,
    *,
    reference: str = REFERENCE_TAG,
    hues: Mapping[str, str] | None = None,
) -> plt.Axes:
    """One panel: throughput against `metric`, the prior methods' frontier shaded, the reference a red star."""
    hues = hues or colors(list(points[SCRUBBER]), reference=reference)
    marked = (
        points
        if PRIOR_FRONTIER in points
        else with_dominance(points, metric, reference=reference)
    )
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
            ax.annotate(
                point[NAME],
                (point[SPEED], point[metric.score]),
                xytext=OURS_LABEL_OFFSET_PT,
                textcoords="offset points",
                ha="right",
                va="center",
                color=OURS_COLOR,
                fontweight="bold",
                fontsize=FONT_SIZE + 1,
            )
    ax.set_xscale("log")
    ax.margins(*AXES_MARGIN)
    ax.set_ylim(*Y_LIM)
    # The staircase runs to the panel's edges, so it is drawn once the points, the log scale and the margins have
    # settled the limits, and those limits are pinned again after it (a fill re-enables autoscaling).
    front = marked.loc[marked[PRIOR_FRONTIER]]
    if not front.empty:
        (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
        xs, ys = frontier_steps(front, metric, left=left, bottom=bottom)
        ax.plot(xs, ys, zorder=2, **FRONTIER_LINE)
        ax.fill_between(xs, bottom, ys, color=DOMINATED_FACE, linewidth=0, zorder=0)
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
    ax.set_xlabel("Throughput [kchars / s]", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel(metric.label, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.tick_params(which="both", labelsize=TICK_FONT_SIZE)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    return ax


def cost_frontier_figure(
    points: pd.DataFrame,
    metric: Metric,
    *,
    reference: str = REFERENCE_TAG,
    hues: Mapping[str, str] | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """One metric's figure at the teaser's size, the legend of prior methods to the right of the panel."""
    hues = hues or colors(list(points[SCRUBBER]), reference=reference)
    marked = with_dominance(points, metric, reference=reference)
    figure, ax = plt.subplots(
        figsize=figsize or FIGSIZE_IN, dpi=PNG_DPI, layout="constrained"
    )
    plot_cost_frontier(marked, metric, ax, reference=reference, hues=hues)
    legend = figure.legend(
        handles=legend_handles(points, hues, reference=reference),
        loc="outside right center",
        frameon=False,
        fontsize=FONT_SIZE,
        **LEGEND_SPACING,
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


def build(
    *,
    runs: Path = DEFAULT_RUNS,
    reference: str = REFERENCE_TAG,
    names: Mapping[str, str] = DISPLAY_NAMES,
    metrics: Sequence[Metric] = METRICS,
    strict: bool = True,
    scored: pd.DataFrame | None = None,
) -> CostFrontier:
    """The joined points and one figure per metric, all sharing the project's hue per system.

    `scored` is a `quality` frame (the notebook builds it from the masking tables' own frame); without one the
    exported masking frame is read.
    """
    points, dropped = frontier_points(
        runs=runs, names=names, strict=strict, scored=scored
    )
    hues = colors(list(points[SCRUBBER]), reference=reference)
    return CostFrontier(
        points=points,
        figures={
            metric.key: cost_frontier_figure(
                points, metric, reference=reference, hues=hues
            )
            for metric in metrics
        },
        marked={
            metric.key: with_dominance(points, metric, reference=reference)
            for metric in metrics
        },
        dropped=tuple(dropped),
    )


def write(
    frontier: CostFrontier, out_dir: Path, *, stem: str = "cost_frontier"
) -> list[Path]:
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
        for fmt in FIGURE_FORMATS:
            path = out_dir / f"{stem}_{key}.{fmt}"
            figure.savefig(path, bbox_inches="tight", dpi=PNG_DPI)
            paths.append(path)
    return paths
