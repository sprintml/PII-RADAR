"""Rank-frequency curves of the surrogate pools: the ranking, the pooling over benchmarks and the panels drawn."""

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from src.detection_bench.benchmarks.value_ranks import (
    ALL_KINDS,
    CUMULATIVE,
    DISTINCT,
    LABEL,
    RANK,
    SCRUBBER,
    SHARE,
    SPANS,
    TOTAL,
    VALUE,
    all_kinds_rank_frame,
    build,
    cell_totals,
    drawn,
    line_styles,
    gold_all_kinds_rank_frame,
    gold_rank_frame,
    panel_kinds,
    plot_pooled_curves,
    rank_frame,
    rank_rows,
    write,
)
from src.detection_bench.benchmarks.cost_frontier import OURS_COLOR, TEASER_COLOR_BY_SCRUBBER
from src.detection_bench.benchmarks.variety import GOLD
from src.detection_bench.scrub_cost.pooling import REFERENCE_TAG

KINDS = ("PERSON_NAME", "EMAIL", "PHONE")
NAMES = {"anonymizer_4b": "Anonymizer 4B", "radar_lora_2x": "PII-RADAR"}
ORDER = tuple(NAMES)


def _result(scrubber: str, benchmark: str, surrogates: dict[str, int]) -> dict:
    return {
        "benchmark": benchmark,
        "dataset": benchmark,
        "data_type": "test",
        "scrubber": scrubber,
        "span_eval": {"radar": {"surrogates": surrogates, "surrogate_docs": {}}},
    }


@pytest.fixture
def results() -> list[dict]:
    """Two benchmarks of one scrubber whose name pool is two values, plus a second scrubber with a single value."""
    return [
        _result("anonymizer_4b", "openpii", {"PERSON_NAME|regenerated|Alex Carter": 30,
                                             "PERSON_NAME|regenerated|Ivy Chen": 10,
                                             "PERSON_NAME|kept|Real Person": 99}),
        _result("anonymizer_4b", "privasis", {"PERSON_NAME|regenerated|Alex Carter": 50,
                                              "PERSON_NAME|placeholder|[Name]": 10}),
        _result("radar_lora_2x", "openpii", {"EMAIL|regenerated|a@example.com": 60}),
    ]


def test_rank_rows_ranks_by_spans_and_shares_the_whole_cell():
    rows = rank_rows({"a": 30, "b": 10, "c": 60})
    assert [row[VALUE] for row in rows] == ["c", "a", "b"]
    assert [row[RANK] for row in rows] == [1, 2, 3]
    assert [row[SHARE] for row in rows] == [0.6, 0.3, 0.1]
    assert [row[CUMULATIVE] for row in rows] == pytest.approx([0.6, 0.9, 1.0])
    assert {row[TOTAL] for row in rows} == {100}
    assert {row[DISTINCT] for row in rows} == {3}


def test_rank_rows_keeps_the_shares_of_the_whole_cell_when_truncated():
    rows = rank_rows({value: 1 for value in "abcde"}, top=2)
    assert len(rows) == 2
    assert rows[0][SHARE] == pytest.approx(0.2)
    assert rows[-1][CUMULATIVE] == pytest.approx(0.4)
    # The cell's size and distinct count are the whole pool's, not the truncated ranks'.
    assert rows[0][TOTAL] == 5
    assert rows[0][DISTINCT] == 5


def test_rank_rows_of_an_empty_cell_is_empty():
    assert rank_rows({}) == []


def test_rank_frame_pools_benchmarks_and_replacement_outcomes_only(results):
    frame = rank_frame(results, KINDS)
    names = frame[(frame[SCRUBBER] == "anonymizer_4b") & (frame[LABEL] == "PERSON_NAME")]
    # 30 + 50 Alex Carter, 10 Ivy Chen, 10 placeholders; the kept span is not a replacement.
    assert list(names[VALUE]) == ["Alex Carter", "Ivy Chen", "[Name]"]
    assert list(names[SPANS]) == [80, 10, 10]
    assert names[TOTAL].iloc[0] == 100
    assert names[SHARE].iloc[0] == pytest.approx(0.8)


def test_rank_frame_restricts_to_the_given_kinds(results):
    assert set(rank_frame(results, ("PERSON_NAME",))[LABEL]) == {"PERSON_NAME"}


def test_gold_rank_frame_pools_the_benchmarks_own_values():
    gold = gold_rank_frame(
        {"openpii": {"PERSON_NAME": {"Jane Doe": 2}}, "privasis": {"PERSON_NAME": {"Jane Doe": 1, "Bo Li": 4}}},
        KINDS,
    )
    assert set(gold[SCRUBBER]) == {GOLD}
    assert list(gold[VALUE]) == ["Bo Li", "Jane Doe"]
    assert list(gold[SPANS]) == [4, 3]


def test_drawn_and_panel_kinds_skip_small_cells(results):
    frame = rank_frame(results, KINDS)
    # The PII-RADAR cell has 60 spans, the Anonymizer name cell 100; a threshold above both leaves nothing.
    assert panel_kinds(frame, KINDS, min_spans=50) == ["PERSON_NAME", "EMAIL"]
    assert panel_kinds(frame, KINDS, min_spans=80) == ["PERSON_NAME"]
    assert panel_kinds(frame, KINDS, min_spans=500) == []
    assert drawn(frame, min_spans=80)[LABEL].unique().tolist() == ["PERSON_NAME"]


def test_panel_kinds_ignores_the_reference_curve(results):
    gold = gold_rank_frame({"openpii": {"PHONE": {"555-0100": 900}}}, KINDS)
    frame = rank_frame(results, KINDS)
    assert "PHONE" not in panel_kinds(gold, KINDS)
    assert "PHONE" not in panel_kinds(frame, KINDS)


def test_all_kinds_rank_frame_pools_every_kind_into_one_cell(results):
    pooled = all_kinds_rank_frame(results, KINDS)
    assert set(pooled[LABEL]) == {ALL_KINDS}
    anonymizer = pooled[pooled[SCRUBBER] == "anonymizer_4b"]
    # The name cell is this scrubber's only one here, so pooling leaves its ranking unchanged.
    assert list(anonymizer[VALUE]) == ["Alex Carter", "Ivy Chen", "[Name]"]
    assert anonymizer[TOTAL].iloc[0] == 100


def test_all_kinds_rank_frame_counts_a_value_once_across_kinds():
    shared = _result("s", "b", {"PERSON_NAME|regenerated|[REDACTED]": 3, "EMAIL|regenerated|[REDACTED]": 5,
                                "EMAIL|regenerated|a@b.c": 2})
    pooled = all_kinds_rank_frame([shared], KINDS)
    assert list(pooled[VALUE]) == ["[REDACTED]", "a@b.c"]
    assert list(pooled[SPANS]) == [8, 2]


def test_gold_all_kinds_rank_frame_pools_kinds_and_benchmarks():
    gold = gold_all_kinds_rank_frame(
        {"openpii": {"PERSON_NAME": {"Bo Li": 4}}, "privasis": {"EMAIL": {"a@b.c": 9}, "PHONE": {"555": 1}}}, KINDS
    )
    assert set(gold[SCRUBBER]) == {GOLD} and set(gold[LABEL]) == {ALL_KINDS}
    assert list(gold[VALUE]) == ["a@b.c", "Bo Li", "555"]
    assert gold[TOTAL].iloc[0] == 14


def test_line_styles_use_the_teaser_colours_and_one_dash_pattern_per_system():
    styles = line_styles(("anonymizer_4b", "openpipe_radar", REFERENCE_TAG, GOLD))
    assert styles["anonymizer_4b"]["color"] == TEASER_COLOR_BY_SCRUBBER["anonymizer_4b"]
    assert styles[REFERENCE_TAG]["color"] == OURS_COLOR
    assert styles[REFERENCE_TAG]["linestyle"] == "-"
    dashes = [str(style["linestyle"]) for style in styles.values()]
    assert len(set(dashes)) == len(dashes)


def test_pooled_curves_draw_ground_truth_in_black(results):
    extra = [
        _result("anonymizer_0_6b", "openpii", {"PERSON_NAME|regenerated|Alex Carter": 80}),
        _result("privasis_cleaner_replace", "openpii", {"PERSON_NAME|regenerated|Pat Lee": 80}),
    ]
    frame = pd.concat(
        [
            all_kinds_rank_frame([*results, *extra], KINDS),
            gold_all_kinds_rank_frame({"openpii": {"PERSON_NAME": {"Jane": 80}}}, KINDS),
        ],
        ignore_index=True,
    )
    names = {
        **NAMES,
        "anonymizer_0_6b": "Anonymizer 0.6B",
        "privasis_cleaner_replace": "Privasis",
        GOLD: "Ground Truth",
    }
    figure = plot_pooled_curves(
        frame,
        order=("anonymizer_0_6b", "anonymizer_4b", "privasis_cleaner_replace", "radar_lora_2x"),
        names=names,
    )
    gold = next(line for line in figure.axes[0].lines if line.get_label() == "Ground Truth")
    assert gold.get_color() == "black"
    cells = cell_totals(rank_frame(results, KINDS)).set_index([SCRUBBER, LABEL])
    row = cells.loc[("anonymizer_4b", "PERSON_NAME")]
    assert row[TOTAL] == 100
    assert row[DISTINCT] == 3
    assert row["top1_share"] == pytest.approx(0.8)
    assert row["top100_share"] == pytest.approx(1.0)
    assert list(cells.reset_index().columns) == [SCRUBBER, LABEL, TOTAL, DISTINCT, "top1_share", "top100_share"]


def test_build_adds_the_pooled_panel_and_its_rows(results):
    ranks = build(results, {"openpii": {"PERSON_NAME": {"Jane Doe": 40, "Bo Li": 60}}},
                  kinds=KINDS, order=ORDER, names=NAMES)
    pooled_rows = ranks.frame[ranks.frame[LABEL] == ALL_KINDS]
    assert set(pooled_rows[SCRUBBER]) == {"anonymizer_4b", "radar_lora_2x", GOLD}
    # Anonymizer's pooled cell is its 100 name spans; PII-RADAR's is its 60 e-mail spans.
    assert pooled_rows[pooled_rows[SCRUBBER] == "anonymizer_4b"][TOTAL].iloc[0] == 100
    for figure in (ranks.pooled, ranks.pooled_cumulative):
        panel = figure.axes[0]
        assert [line.get_label() for line in panel.lines] == ["Anonymizer 4B", "PII-RADAR", "Ground Truth"]
        assert panel.get_xscale() == "log" and panel.get_yscale() == "log"
    # The pooled figure draws the share at each rank, its cumulative twin the running share.
    radar_share = next(line for line in ranks.pooled.axes[0].lines if line.get_label() == "PII-RADAR")
    radar_cumulative = next(line for line in ranks.pooled_cumulative.axes[0].lines if line.get_label() == "PII-RADAR")
    assert list(radar_share.get_ydata()) == [1.0] and list(radar_cumulative.get_ydata()) == [1.0]
    anonymizer_cumulative = next(
        line for line in ranks.pooled_cumulative.axes[0].lines if line.get_label() == "Anonymizer 4B"
    )
    assert list(anonymizer_cumulative.get_ydata()) == pytest.approx([0.8, 0.9, 1.0])
    # The pooled rows never become a panel of the per-kind grid.
    assert ALL_KINDS not in [axis.get_title() for axis in ranks.density.axes]


def test_build_draws_one_panel_per_kind_with_a_curve(results):
    ranks = build(
        results,
        # The reference curve is held to the same MIN_CELL_SPANS as a system curve.
        {"openpii": {"PERSON_NAME": {"Jane Doe": 40, "Bo Li": 60}}},
        kinds=KINDS,
        order=ORDER,
        names=NAMES,
    )
    assert set(ranks.frame[SCRUBBER]) == {"anonymizer_4b", "radar_lora_2x", GOLD}
    # Both figures share the panel set: the kinds a system draws, the gold curve added where it exists. A panel is
    # titled with the kind's display name (`surrogate_outcomes.KIND_NAMES`), else with the kind itself.
    assert [axis.get_title() for axis in ranks.density.axes if axis.get_visible()] == ["PERSON_NAME", "E-mail"]
    assert [axis.get_title() for axis in ranks.cumulative.axes if axis.get_visible()] == ["PERSON_NAME", "E-mail"]
    name_panel = next(axis for axis in ranks.density.axes if axis.get_title() == "PERSON_NAME")
    assert [line.get_label() for line in name_panel.lines] == ["Anonymizer 4B", "Ground Truth"]
    assert name_panel.get_xscale() == "log" and name_panel.get_yscale() == "log"


def test_write_puts_the_frames_and_every_figure_in_the_directory(results, tmp_path):
    ranks = build(results, {}, kinds=KINDS, order=ORDER, names=NAMES)
    paths = write(ranks, tmp_path)
    assert [path.name for path in paths] == [
        "value_ranks.csv",
        "value_ranks_cells.csv",
        "value_ranks_density.pdf",
        "value_ranks_density.png",
        "value_ranks_cumulative.pdf",
        "value_ranks_cumulative.png",
        "value_ranks_all_density.pdf",
        "value_ranks_all_density.png",
        "value_ranks_all_cumulative.pdf",
        "value_ranks_all_cumulative.png",
    ]
    assert all(path.exists() for path in paths)
    written = pd.read_csv(tmp_path / "value_ranks.csv")
    assert list(written.columns) == [SCRUBBER, LABEL, RANK, VALUE, SPANS, SHARE, CUMULATIVE, TOTAL, DISTINCT]
    assert set(written[LABEL]) == {"PERSON_NAME", "EMAIL", ALL_KINDS}
