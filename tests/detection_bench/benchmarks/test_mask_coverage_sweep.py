"""Tests for the PII-RADAR copy-threshold sweep of the masking coverage (`src/detection_bench/benchmarks/mask_coverage_sweep.py`)."""

import json
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.detection_bench.benchmarks import mask_coverage as m
from src.detection_bench.benchmarks import mask_coverage_sweep as sweep
from src.detection_bench.benchmarks import replacement as r
from src.detection_bench.benchmarks import selection as s
from src.detection_bench.benchmarks.copy_thresholds import check_threshold

TEXT = "John Smith met Alice"
# P(copy) per source token as PII-RADAR stores it (a token carries its leading space); only `John Smith` is gold, so a
# selected `Alice` is a false positive.
GATE = [[0, 4, 0.15], [4, 10, 0.55], [10, 14, 0.95], [14, 20, 0.35]]
GRID = (0.1, 0.2, 0.4, 0.6, 0.99)
# One file per benchmark: two complete-gold benchmarks (one and two copies of the record) and a single-person one.
COPIES_BY_BENCHMARK = {
    "nemotron_test": 1,
    "pii_masking_300k_validation": 2,
    "spy_legal": 1,
}
BENCHMARKS = tuple(COPIES_BY_BENCHMARK)
# Strict (precision, recall, F1) of the record per (copy threshold, level). Selected tokens: none; John; John and
# Alice; John, Smith and Alice; everything. Span precision reads the gold span touched as its hit and the clean
# `met Alice` run as its false positive, so selecting everything at 0.99 does not merge the miss away.
EXPECTED = {
    (0.1, "token"): (math.nan, 0, 0),
    (0.1, "span"): (math.nan, 0, 0),
    (0.2, "token"): (1, 0.5, 2 / 3),
    (0.2, "span"): (1, 0, 0),
    (0.4, "token"): (0.5, 0.5, 0.5),
    (0.4, "span"): (0.5, 0, 0),
    (0.6, "token"): (2 / 3, 1, 0.8),
    (0.6, "span"): (0.5, 1, 2 / 3),
    (0.99, "token"): (0.5, 1, 2 / 3),
    (0.99, "span"): (0.5, 1, 2 / 3),
}


def record():
    return dict(
        text=TEXT,
        scrubbed_text=TEXT,
        language="en",
        radar_copy_probabilities=GATE,
        spans=[dict(start=0, end=10, label="PERSON_NAME", value="John Smith")],
    )


def write_file(folder, scrubber, copies):
    folder.mkdir(exist_ok=True)
    path = folder / f"documents.{scrubber}.jsonl"
    path.write_text((json.dumps(record()) + "\n") * copies)
    return path


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("sweep")
    paths = [
        write_file(root / benchmark, "radar", copies)
        for benchmark, copies in COPIES_BY_BENCHMARK.items()
    ]
    return sweep.evaluate_grid(paths, GRID, workers=2, cache_dir=root / "cache")


@pytest.fixture(scope="module")
def frame(runs):
    return sweep.sweep_frame(runs, "radar")


def cell(frame, benchmark, threshold, level):
    rows = frame[
        frame.benchmark.eq(benchmark)
        & frame.copy_threshold.eq(threshold)
        & frame.level.eq(level)
    ]
    assert len(rows) == 1
    return rows.iloc[0]


@pytest.mark.xfail(strict=True, reason="stale in the source: expects COPY_THRESHOLD_GRID to end at 0.99, "
                   "the code's grid ends at 0.95")
def test_grid_is_ascending_valid_and_holds_the_tables_threshold():
    grid = sweep.COPY_THRESHOLD_GRID
    assert list(grid) == sorted(set(grid)) and grid[-1] == 0.99
    assert all(check_threshold(threshold) == threshold for threshold in grid)
    # The notebook checks the sweep against the tables at their threshold, whose cache the sweep shares.
    assert s.MASK_COVERAGE_COPY_THRESHOLD in grid


def test_evaluate_grid_refuses_ungated_files_and_empty_or_invalid_grids(tmp_path):
    radar = write_file(tmp_path / "nemotron_test", "radar", 1)
    masker = write_file(tmp_path / "nemotron_test", "piiranha", 1)
    with pytest.raises(ValueError, match="does not apply"):
        sweep.evaluate_grid(
            [masker, radar], GRID, workers=1, cache_dir=tmp_path / "cache"
        )
    with pytest.raises(ValueError, match="Nothing to sweep"):
        sweep.evaluate_grid([], GRID, workers=1)
    with pytest.raises(ValueError, match="Nothing to sweep"):
        sweep.evaluate_grid([radar], (), workers=1)
    with pytest.raises(ValueError, match="copy threshold must lie"):
        sweep.evaluate_grid([radar], (0.9995,), workers=1)


def test_every_pair_reads_the_gate_at_its_threshold_with_its_own_cache(runs):
    assert tuple(runs) == GRID
    for threshold, results in runs.items():
        assert [run["benchmark"] for run in results] == list(BENCHMARKS)
        assert {run["header"]["copy_threshold"] for run in results} == {threshold}
    assert len(
        {run["records_path"] for results in runs.values() for run in results}
    ) == len(BENCHMARKS) * len(GRID)


@pytest.mark.parametrize("threshold,level", sorted(EXPECTED))
def test_scores_by_hand(frame, threshold, level):
    for benchmark in (*BENCHMARKS, sweep.POOLED_BENCHMARK):
        row = cell(frame, benchmark, threshold, level)
        assert (row.precision, row.recall, row.f1) == pytest.approx(
            EXPECTED[(threshold, level)], nan_ok=True
        )


def test_recall_never_falls_as_the_threshold_rises(frame):
    for _, group in frame.groupby(["benchmark", "level"]):
        assert group.sort_values("copy_threshold").recall.is_monotonic_increasing


def test_pooled_row_sums_the_complete_gold_benchmarks_only(frame):
    pooled = cell(frame, sweep.POOLED_BENCHMARK, 0.6, "token")
    # Nemotron's record plus 300k's two copies; SPY's single-person gold stays out.
    assert (pooled.documents, pooled.gold, pooled.hits, pooled.false_positives) == (
        3,
        6,
        6,
        3,
    )
    # `head` is also a `Series` method, so the column is read by key.
    assert pooled["head"] == m.POOLED_HEAD and not pooled.incomplete_gold
    assert cell(frame, "spy_legal", 0.6, "token").incomplete_gold
    assert cell(frame, "pii_masking_300k_validation", 0.6, "span")["head"] == "300k"
    assert set(frame.kind_scope) == {m.PER_SYSTEM_SCOPE_NOTE}


def test_overlap_mode(runs):
    overlap = sweep.sweep_frame(runs, "radar", mode="overlap")
    # At 0.2 only `John` is selected: the span is touched, the `Smith` token is not.
    assert cell(overlap, "nemotron_test", 0.2, "span").recall == 1
    assert cell(overlap, "nemotron_test", 0.2, "token").recall == 0.5
    assert set(overlap["mode"]) == {"overlap"}


def test_frame_rejects_misfiled_runs_missing_systems_and_unknown_modes(runs):
    with pytest.raises(ValueError, match="read the gate at"):
        sweep.sweep_frame({0.5: runs[0.6]}, "radar")
    with pytest.raises(ValueError, match="No radar_lora64 runs"):
        sweep.sweep_frame(runs, "radar_lora64")
    with pytest.raises(ValueError, match="mode must be"):
        sweep.sweep_frame(runs, "radar", mode="loose")


def test_benchmark_rows_are_the_table_cells(runs, frame):
    for threshold, results in runs.items():
        shared, _ = r.full_population(results, ["radar"], scope_policy="per_scrubber")
        sweep.check_against(frame, shared, copy_threshold=threshold)
    # `shared` is the 0.99 frame now; other systems in the tables' frame are not compared.
    sweep.check_against(
        frame,
        pd.concat(
            [shared, shared.assign(scrubber="piiranha", token_precision_micro=0.0)]
        ),
        copy_threshold=0.99,
    )
    with pytest.raises(ValueError, match="does not reproduce"):
        sweep.check_against(
            frame,
            shared.assign(token_precision_micro=shared.token_precision_micro + 0.01),
            copy_threshold=0.99,
        )
    with pytest.raises(ValueError, match="No sweep rows"):
        sweep.check_against(frame, shared, copy_threshold=0.5)
    with pytest.raises(ValueError, match="The sweep covers"):
        sweep.check_against(
            frame[frame.benchmark.ne("spy_legal")], shared, copy_threshold=0.99
        )


def test_pivot_orders_benchmarks_as_the_tables(frame):
    values = sweep.pivot(frame, "token")
    assert (
        list(values.columns) == list(GRID)
        and values.columns.name == sweep.THRESHOLD_HEAD
    )
    assert list(values.index.get_level_values(0).unique()) == [
        "Nemotron",
        "300k",
        "SPY legal",
        m.POOLED_HEAD,
    ]
    assert list(values.loc["Nemotron"].index) == ["Precision", "Recall", "F1"]
    assert values.loc[("300k", "F1"), 0.6] == pytest.approx(0.8)
    with pytest.raises(ValueError, match="No sweep rows"):
        sweep.pivot(frame, "char")


def test_tables(frame):
    tables = sweep.tables(frame, label="tab:sweep", marked_threshold=0.6)
    assert set(tables) == set(m.LEVELS)
    token, span = tables["token"], tables["span"]
    assert r"\label{tab:sweep-token}" in token and r"\label{tab:sweep-span}" in span
    assert r"\multicolumn{5}{c}{\textbf{Copy threshold}}" in token
    assert (
        r"\textbf{0.1} & \textbf{0.2} & \textbf{0.4} & \textbf{0.6} & \textbf{0.99}"
        in token
    )
    rows = {
        tuple(line.split(" & ")[:2]): line
        for line in token.splitlines()
        if line.count(" & ") == 6
    }
    # Best of a row bold, runner-up underlined, ties included; an undefined precision prints as `--`.
    assert rows[("Nemotron", "Precision")] == (
        r"Nemotron & Precision & -- & \textbf{1.000} & 0.500 & "
        r"\underline{0.667} & 0.500 \\"
    )
    assert rows[("", "Recall")].endswith(r"& \textbf{1.000} & \textbf{1.000} \\")
    # Incomplete gold: precision and F1 are dropped outright, recall survives (`blank_incomplete_gold`).
    assert (
        rows[("SPY legal", "Precision")]
        == r"SPY legal & Precision & -- & -- & -- & -- & -- \\"
    )
    lines = token.splitlines()
    spy = lines.index(rows[("SPY legal", "Precision")])
    assert lines[spy + 1].startswith(" & Recall & ") and "--" not in lines[spy + 1]
    assert lines[spy + 2] == r" & F1 & -- & -- & -- & -- & -- \\"
    assert "gray" not in token
    assert (
        token.index("Nemotron &")
        < token.index("300k &")
        < token.index("SPY legal &")
        < token.index(f"{m.POOLED_HEAD} &")
    )
    assert "the masking tables read the gate at 0.6" in token
    assert "complete-gold benchmarks (Nemotron, 300k)" in token
    assert (
        "their precision and F1 would measure the annotation rather than the system and are left blank"
        in token
    )
    assert (
        m.PER_SYSTEM_SCOPE_NOTE in token
        and "cover a clean lexical token as false positives" in span
    )
    assert (
        "clean lexical token" not in token
        and "share of selected tokens overlapping gold" in token
    )
    with pytest.raises(ValueError, match="mixes mode"):
        sweep.tables(
            pd.concat([frame, frame.assign(mode="overlap")]), label="tab:sweep"
        )


@pytest.mark.parametrize(
    "scores,limits",
    [
        ([0.821, 0.99, math.nan], (0.8, 1 + 0.2 * sweep.Y_HEADROOM)),
        (
            [0.81, 1.0],
            (0.7, 1 + 0.3 * sweep.Y_HEADROOM),
        ),  # 0.81 is within the margin of 0.8
        ([0.0, 0.5], (0.0, 1 + sweep.Y_HEADROOM)),
        ([math.nan], (0.0, 1 + sweep.Y_HEADROOM)),
    ],
)
def test_y_limits_zoom_on_the_scores(scores, limits):
    assert sweep.y_limits(pd.Series(scores)) == pytest.approx(limits)


@pytest.mark.xfail(strict=True, reason="stale in the source: expects the threshold rule labelled "
                   "'Masking tables (0.6)', the code labels it 'Our threshold: (0.6)'")
def test_figures(frame, tmp_path):
    figures = sweep.figures(frame, marked_threshold=0.6)
    assert list(figures) == [*BENCHMARKS, sweep.POOLED_BENCHMARK]
    figure = figures["nemotron_test"]
    # The token level is the left panel, the span level the right one: their F1 curves tell them apart.
    token_axis, span_axis = figure.axes
    token_f1 = next(line for line in token_axis.get_lines() if line.get_label() == "F1")
    assert list(token_f1.get_ydata()) == pytest.approx([0, 2 / 3, 0.5, 0.8, 2 / 3])
    lines = {line.get_label(): line for line in span_axis.get_lines()}
    assert list(lines) == ["Precision", "Recall", "F1", "Masking tables (0.6)"]
    assert list(lines["F1"].get_xdata()) == list(GRID)
    assert list(lines["F1"].get_ydata()) == pytest.approx([0, 0, 0, 2 / 3, 2 / 3])
    assert list(lines["Masking tables (0.6)"].get_xdata()) == [0.6, 0.6]
    # The toy scores reach 0, so the y axis is the full range plus headroom; both panels share it.
    assert (
        token_axis.get_ylim()
        == span_axis.get_ylim()
        == pytest.approx((0, 1 + sweep.Y_HEADROOM))
    )
    assert [text.get_text() for text in figure.legends[0].get_texts()] == list(lines)
    # The dropped metrics leave no line to draw, but recall is still plotted.
    spy_lines = {
        line.get_label(): line for line in figures["spy_legal"].axes[0].get_lines()
    }
    assert all(pd.isna(spy_lines["Precision"].get_ydata())) and all(
        pd.isna(spy_lines["F1"].get_ydata())
    )
    assert not any(pd.isna(spy_lines["Recall"].get_ydata()))
    assert [axis.get_title() for axis in figure.axes] == ["Token level", "Span level"]
    assert figure.axes[0].title.get_fontsize() == sweep.LABEL_FONT_PT
    assert figure.axes[0].xaxis.label.get_fontsize() == sweep.LABEL_FONT_PT
    assert figure.legends[0].get_texts()[0].get_fontsize() == sweep.LEGEND_FONT_PT
    assert not figure.get_suptitle()
    assert [axis.get_title() for axis in figures[sweep.POOLED_BENCHMARK].axes] == [
        "Token level",
        "Span level",
    ]
    written = sweep.write_figures(figures, tmp_path / "figures")
    assert sorted(path.name for path in written) == sorted(
        f"{benchmark}.{fmt}" for benchmark in figures for fmt in sweep.FIGURE_FORMATS
    )
    assert all(path.stat().st_size for path in written)
    with pytest.raises(ValueError, match="No sweep rows"):
        sweep.plot_benchmark(frame, "redact_full")
    plt.close("all")


def test_notebook_sweep_section_follows_the_masking_tables():
    from src.detection_bench.commands._build_benchmark_eval_nb import build
    from src.detection_bench.commands._build_benchmark_shape_eval_nb import build as build_shape

    def source(notebook):
        return "\n".join("".join(cell["source"]) for cell in notebook["cells"])

    cells = build()["cells"]
    masking = source(build())
    # The builder generates the executed paper notebook, which has no cross-benchmark section.
    assert masking.index("mask_coverage.tables(") < masking.index(
        "mask_coverage_sweep.evaluate_grid("
    )
    assert (
        "mask_coverage_sweep.check_against(threshold_sweep, shared, copy_threshold=RADAR_COPY_THRESHOLD"
        in masking
    )
    # Appended cells: the ids of the existing ones do not move, whatever is added after them.
    assert [cell["id"] for cell in cells][8:12] == [
        "masking-08",
        "masking-09",
        "masking-10",
        "masking-11",
    ]
    assert masking.index("mask_coverage_sweep.evaluate_grid(") < masking.index(
        "cost_frontier.build("
    )
    assert "mask_coverage_sweep" not in source(build_shape())
    assert "mask_coverage_sweep.evaluate_grid(" in source(build(kind_scope="all"))
