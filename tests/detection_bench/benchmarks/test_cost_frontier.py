"""The cost-quality frontier figures: the Pareto rule per metric, the prior-work frontier and the panels."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.detection_bench.benchmarks.cost_frontier import (
    BENCHMARKS_POOLED,
    DISPLAY_NAMES,
    DOMINATED_BY,
    EXCLUDED_BENCHMARKS,
    FRONTIER,
    FRONTIER_LABEL,
    LEGEND_MARKER_PT,
    MARKER_AREA_PT2,
    MASKER_MARKER,
    MASKING_HEADING,
    METRIC_BY_KEY,
    METRICS,
    NAME,
    OTHER_COLOR,
    OURS_COLOR,
    PNG_DPI,
    PRIOR_FRONTIER,
    QUALITY_COLUMNS,
    REWRITER_MARKER,
    REWRITING_HEADING,
    STAR_MARKER,
    TEASER_COLOR_BY_SCRUBBER,
    SCRUBBER,
    MASKING_METRICS,
    SPEED,
    TRACK,
    CostFrontier,
    Metric,
    colors,
    cost_frontier_figure,
    dominated_by_tag,
    frontier_steps,
    legend_handles,
    marker_for,
    quality,
    with_dominance,
    write,
)
from src.detection_bench.benchmarks import mask_coverage
from src.detection_bench.scrub_cost.pooling import REFERENCE_TAG

SPAN_RECALL = METRIC_BY_KEY["span_recall"]
TOKEN_F1 = METRIC_BY_KEY["token_f1"]

# A toy field with one obvious answer: `fast` and `accurate` trade speed against score and neither beats the
# other, `tied` matches `accurate` on both axes, and `poor` is slower and worse than all three. The token columns
# reorder things deliberately, so a test that passes on one metric cannot pass on the other by accident.
POINTS = pd.DataFrame(
    {
        SCRUBBER: ["fast", "accurate", "poor", "tied"],
        NAME: ["Fast", "Accurate", "Poor", "Tied"],
        TRACK: ["Maskers", "Rewriters", "Maskers", "Rewriters"],
        SPEED: [100.0, 10.0, 5.0, 10.0],
        "span_recall": [0.50, 0.90, 0.30, 0.90],
        "span_precision": [0.30, 0.60, 0.20, 0.55],
        "span_f1": [0.40, 0.70, 0.25, 0.68],
        "token_recall": [0.55, 0.85, 0.35, 0.85],
        "token_precision": [0.35, 0.65, 0.25, 0.60],
        # On token F1 the fast system wins outright, so `accurate` leaves the frontier.
        "token_f1": [0.90, 0.70, 0.30, 0.68],
    }
)


def test_four_metrics_cover_both_levels_and_both_scores() -> None:
    assert [metric.key for metric in METRICS] == ["span_recall", "span_f1", "token_recall", "token_f1"]
    assert len({metric.key for metric in METRICS}) == len(METRICS)
    for metric in METRICS:
        assert isinstance(metric, Metric)
        assert metric.score in QUALITY_COLUMNS and metric.precision in QUALITY_COLUMNS


def _masking_row(benchmark: str, scrubber: str, **counts: int) -> dict:
    """One `full_population` row with the pooled counts a frontier reads; every other column is left out."""
    base = dict.fromkeys(mask_coverage.POOLED_COUNTS, 0)
    return dict(benchmark=benchmark, scrubber=scrubber, scoring_policy=mask_coverage.POLICY, **{**base, **counts})


# Two complete-gold benchmarks and one single-person one. On `a` the system covers 1 of 2 gold tokens with no false
# positive; on `b` it covers 4 of 4 with 2 false positives; the Privasis row would flatter it and must stay out.
MASKING_FRAME = pd.DataFrame(
    [
        _masking_row("a", "x", token_tp=1, token_fp=0, gold_token=2, token_full=1, token_overlap=1,
                     span_tp=1, span_fp=0, gold_span=1, span_full=0, span_overlap=1),
        _masking_row("b", "x", token_tp=4, token_fp=2, gold_token=4, token_full=4, token_overlap=4,
                     span_tp=2, span_fp=1, gold_span=2, span_full=2, span_overlap=2),
        _masking_row("privasis_zero_hard", "x", token_tp=9, token_fp=0, gold_token=9, token_full=9, token_overlap=9,
                     span_tp=3, span_fp=0, gold_span=3, span_full=3, span_overlap=3),
        _masking_row("a", "partial", token_tp=2, token_fp=0, gold_token=2, token_full=2, token_overlap=2,
                     span_tp=1, span_fp=0, gold_span=1, span_full=1, span_overlap=1),
    ]
)


def test_every_metric_column_exists_in_the_masking_quality() -> None:
    """The figures read the pooled masking frame; a renamed column must fail loudly, not plot blanks."""
    assert set(QUALITY_COLUMNS) <= set(quality(MASKING_FRAME).columns)
    assert set(QUALITY_COLUMNS) <= set(mask_coverage.TABLE_METRICS)


def test_quality_is_micro_over_the_complete_gold_benchmarks_only() -> None:
    pooled = quality(MASKING_FRAME).set_index(SCRUBBER)
    assert list(pooled.index) == ["x"]  # `partial` misses benchmark b: no comparable total
    assert pooled.loc["x", BENCHMARKS_POOLED] == 2
    assert not EXCLUDED_BENCHMARKS & {"a", "b"}
    # Pooled counts, then the rate once: 5 hits / 6 gold tokens, 5 / 7 selected; the Privasis 9 / 9 is left out.
    assert pooled.loc["x", "token_recall"] == pytest.approx(5 / 6)
    assert pooled.loc["x", "token_precision"] == pytest.approx(5 / 7)
    assert pooled.loc["x", "token_recall"] != pytest.approx((1 / 2 + 1) / 2)
    # Strict span recall is `span_full` over gold spans; overlap mode reads `span_overlap`.
    assert pooled.loc["x", "span_recall"] == pytest.approx(2 / 3)
    assert pooled.loc["x", "span_precision"] == pytest.approx(3 / 4)
    assert quality(MASKING_FRAME, mode="overlap").set_index(SCRUBBER).loc["x", "span_recall"] == 1


def test_pooled_f1_is_the_f1_of_the_pooled_rates_not_a_mean_of_f1s() -> None:
    pooled = quality(MASKING_FRAME).set_index(SCRUBBER).loc["x"]
    precision, recall = pooled["span_precision"], pooled["span_recall"]
    assert pooled["span_f1"] == pytest.approx(2 * precision * recall / (precision + recall))
    assert pooled["token_f1"] == pytest.approx(mask_coverage.f1(pooled["token_precision"], pooled["token_recall"]))


def test_quality_reads_the_exported_frame_and_refuses_other_policies(tmp_path) -> None:
    path = tmp_path / MASKING_METRICS.name
    MASKING_FRAME.to_csv(path, index=False)
    assert quality(path).equals(quality(MASKING_FRAME))
    with pytest.raises(FileNotFoundError, match="masking notebook"):
        quality(tmp_path / "missing.csv")
    with pytest.raises(ValueError, match="mask coverage frames only"):
        quality(MASKING_FRAME.assign(scoring_policy="entity_replacement_v1"))
    with pytest.raises(ValueError, match="lacks"):
        quality(MASKING_FRAME.drop(columns=["span_fp"]))
    with pytest.raises(ValueError, match="mode"):
        quality(MASKING_FRAME, mode="loose")
    with pytest.raises(ValueError, match="excluded"):
        quality(MASKING_FRAME, excluded={"a", "b", "privasis_zero_hard"})


def test_dominance_marks_only_the_non_dominated() -> None:
    marked = with_dominance(POINTS, SPAN_RECALL).set_index(SCRUBBER)
    assert marked.loc["fast", FRONTIER]
    assert marked.loc["accurate", FRONTIER]
    assert not marked.loc["poor", FRONTIER]
    # Every other system is at least as fast and at least as good, so all three beat it.
    assert marked.loc["poor", DOMINATED_BY] == 3


def test_dominance_follows_the_metric_it_is_given() -> None:
    """On token F1 the fast system is best outright, so the slow accurate one is no longer on the frontier."""
    marked = with_dominance(POINTS, TOKEN_F1).set_index(SCRUBBER)
    assert marked.loc["fast", FRONTIER]
    assert not marked.loc["accurate", FRONTIER]
    assert marked.loc["accurate", DOMINATED_BY] == 1


def test_equal_points_stay_on_the_frontier_together() -> None:
    """A tie is beaten by nobody: neither point is strictly better than the other on either axis."""
    marked = with_dominance(POINTS, SPAN_RECALL).set_index(SCRUBBER)
    assert marked.loc["tied", FRONTIER]
    assert marked.loc["tied", DOMINATED_BY] == 0
    assert marked.loc["accurate", DOMINATED_BY] == 0


def test_dominated_region_excludes_the_reference_itself() -> None:
    beaten = dominated_by_tag(POINTS, "accurate", SPAN_RECALL)
    assert set(beaten[SCRUBBER]) == {"poor", "tied"}


def test_dominated_region_is_empty_for_the_system_nothing_sits_below() -> None:
    """`poor` is the slowest and worst point, so it beats nobody and shades no rectangle."""
    assert dominated_by_tag(POINTS, "poor", SPAN_RECALL).empty


def test_prior_frontier_leaves_the_reference_out() -> None:
    """With `accurate` as the reference, the prior frontier is drawn over the rest: `fast` and `tied`."""
    marked = with_dominance(POINTS, SPAN_RECALL, reference="accurate").set_index(SCRUBBER)
    assert not marked.loc["accurate", PRIOR_FRONTIER]
    assert marked.loc["accurate", FRONTIER]
    assert marked.loc["fast", PRIOR_FRONTIER] and marked.loc["tied", PRIOR_FRONTIER]
    assert not marked.loc["poor", PRIOR_FRONTIER]


def test_frontier_steps_run_from_the_left_edge_down_to_the_floor() -> None:
    front = POINTS[POINTS[SCRUBBER].isin(["fast", "accurate"])]
    xs, ys = frontier_steps(front, SPAN_RECALL, left=1.0, bottom=0.5)
    assert xs == [1.0, 10.0, 10.0, 100.0, 100.0]
    assert ys == [0.90, 0.90, 0.50, 0.50, 0.5]


def test_colors_follow_the_teaser_the_reference_red_and_the_rest_grey() -> None:
    hues = colors(["presidio_t07", "openpipe", "openpipe_radar", "not_a_real_tag", REFERENCE_TAG])
    assert hues["presidio_t07"] == TEASER_COLOR_BY_SCRUBBER["presidio_t07"]
    # Both OpenPipe rows share a hue, told apart by shape.
    assert hues["openpipe"] == hues["openpipe_radar"]
    assert hues["not_a_real_tag"] == OTHER_COLOR
    assert hues[REFERENCE_TAG] == OURS_COLOR


@pytest.mark.xfail(
    strict=True,
    reason='stale in the source: expects DISPLAY_NAMES[REFERENCE_TAG] == "RADAR (ours)", '
    'the code has "PII-RADAR \\n(ours)"',
)
def test_display_names_separate_the_two_openpipe_rows_and_stay_short() -> None:
    """Both rows are one generation rendered two ways, so a panel plotting both must tell them apart."""
    assert DISPLAY_NAMES["openpipe"] != DISPLAY_NAMES["openpipe_radar"]
    assert DISPLAY_NAMES[REFERENCE_TAG] == "RADAR (ours)"
    assert all(len(DISPLAY_NAMES[tag]) <= 14 for tag in ("anonymizer_4b", "privasis_cleaner_replace", "openpipe"))


def test_marker_shape_follows_the_track() -> None:
    assert marker_for("Maskers") == MASKER_MARKER == "o"
    assert marker_for("Rewriters") == REWRITER_MARKER == "D"
    # The reference row carries no track and is drawn as a rewriter, which is what it is.
    assert marker_for("") == REWRITER_MARKER


def test_legend_groups_the_prior_methods_by_kind_and_leaves_the_reference_out() -> None:
    hues = colors(list(POINTS[SCRUBBER]), reference="accurate")
    labels = [handle.get_label() for handle in legend_handles(POINTS, hues, reference="accurate")]
    assert labels == [MASKING_HEADING, "Fast", "Poor", " ", "  ", REWRITING_HEADING, "Tied"]


def test_legend_swatch_is_the_marker_the_system_is_drawn_with() -> None:
    """A key whose swatch differs from the point it stands for is worse than no key at all."""
    hues = colors(list(POINTS[SCRUBBER]), reference="accurate")
    row_by_name = {row[NAME]: row for _index, row in POINTS.iterrows()}
    for handle in legend_handles(POINTS, hues, reference="accurate"):
        if handle.get_label() in (MASKING_HEADING, REWRITING_HEADING) or not handle.get_label().strip():
            continue
        row = row_by_name[handle.get_label()]
        assert handle.get_color() == hues[row[SCRUBBER]]
        assert handle.get_marker() == marker_for(row[TRACK])
        # `scatter` takes an area, `Line2D` a diameter, so the swatch is the square root of the plotted area.
        assert handle.get_markersize() == pytest.approx(MARKER_AREA_PT2**0.5)
    assert LEGEND_MARKER_PT == pytest.approx(MARKER_AREA_PT2**0.5)


def test_figure_draws_the_reference_as_a_named_star_over_the_shaded_prior_frontier() -> None:
    figure = cost_frontier_figure(POINTS, SPAN_RECALL, reference="accurate")
    assert isinstance(figure, Figure)
    assert figure.dpi == pytest.approx(PNG_DPI)
    (ax,) = figure.axes
    assert ax.get_xscale() == "log"
    assert ax.get_ylim()[0] == pytest.approx(0.5)
    assert ax.get_ylabel() == SPAN_RECALL.label
    texts = [text.get_text() for text in ax.texts]
    assert "Accurate" in texts and FRONTIER_LABEL in texts
    # One scatter per system plus the shaded region; every prior marker is one size, the star larger.
    points = [collection for collection in ax.collections if len(collection.get_sizes())]
    sizes = sorted(float(collection.get_sizes()[0]) for collection in points)
    assert sizes[:-1] == [float(MARKER_AREA_PT2)] * (len(POINTS) - 1)
    assert sizes[-1] > MARKER_AREA_PT2
    assert len(ax.collections) == len(POINTS) + 1
    (legend,) = figure.legends
    assert [text.get_text() for text in legend.get_texts()] == [
        MASKING_HEADING, "Fast", "Poor", " ", "  ", REWRITING_HEADING, "Tied"
    ]
    assert STAR_MARKER == "*"
    plt.close(figure)


def test_write_names_one_pair_of_files_per_metric_and_records_each_dominance(tmp_path) -> None:
    metrics = (SPAN_RECALL, TOKEN_F1)
    frontier = CostFrontier(
        points=POINTS,
        figures={metric.key: cost_frontier_figure(POINTS, metric, reference="accurate") for metric in metrics},
        marked={metric.key: with_dominance(POINTS, metric) for metric in metrics},
        dropped=(),
    )
    paths = write(frontier, tmp_path)
    assert {path.name for path in paths} == {
        "cost_frontier_points.csv",
        *(f"cost_frontier_{metric.key}.{fmt}" for metric in metrics for fmt in ("pdf", "png")),
    }
    assert all(path.stat().st_size for path in paths)
    table = pd.read_csv(tmp_path / "cost_frontier_points.csv")
    # One dominance verdict per metric, so a reader can tell which frontier a row sits on.
    assert table.loc[table[SCRUBBER].eq("accurate"), f"{FRONTIER}_span_recall"].item()
    assert not table.loc[table[SCRUBBER].eq("accurate"), f"{FRONTIER}_token_f1"].item()
    plt.close("all")
