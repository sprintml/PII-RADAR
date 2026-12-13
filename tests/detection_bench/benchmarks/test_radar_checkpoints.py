"""The checkpoint views of the masking-coverage sweep: step order, best thresholds, matched precision, figures."""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.detection_bench.benchmarks import radar_checkpoints
from src.detection_bench.benchmarks.mask_coverage_sweep import POOLED_BENCHMARK
from src.detection_bench.benchmarks.radar_checkpoints import (
    best_thresholds,
    checkpoint_step,
    curve_table,
    matched_precision,
    recall_at_precision,
    system_order,
    with_steps,
)

SYSTEMS = ("pii_radar", "radar_ckpts_1562", "radar_ckpts_781")
THRESHOLDS = (0.5, 0.9)
BENCHMARK_HEADS = {POOLED_BENCHMARK: "Micro avg", "nemotron_test": "Nemotron"}


def _sweep() -> pd.DataFrame:
    """A small stacked sweep: precision falls and recall rises with the threshold, both shifted per system."""
    rows = []
    for rank, system in enumerate(SYSTEMS):
        for index, threshold in enumerate(THRESHOLDS):
            for benchmark, head in BENCHMARK_HEADS.items():
                for level in ("token", "span"):
                    precision = 0.95 - 0.10 * index - 0.01 * rank
                    recall = 0.80 + 0.05 * index + 0.01 * rank
                    rows.append(
                        dict(
                            scrubber=system, benchmark=benchmark, head=head, copy_threshold=threshold, level=level,
                            precision=precision, recall=recall, f1=2 * precision * recall / (precision + recall),
                        )
                    )
    return with_steps(pd.DataFrame(rows))


def test_checkpoint_steps_come_from_the_tag_and_order_the_systems():
    assert checkpoint_step("radar_ckpts_7029") == 7029
    assert checkpoint_step("pii_radar") is None
    assert system_order(SYSTEMS) == ["radar_ckpts_781", "radar_ckpts_1562", "pii_radar"]
    steps = with_steps(pd.DataFrame({"scrubber": list(SYSTEMS)}))["step"]
    assert str(steps.dtype) == "Int64"
    assert steps.isna().tolist() == [True, False, False]


@pytest.mark.parametrize(
    ("target", "expected_recall", "lower_bound"),
    [
        (0.90, 0.85, False),  # an exact grid point
        (0.85, 0.875, False),  # halfway along the segment from (0.90, 0.85) to (0.80, 0.90)
        (0.70, 0.90, True),  # the whole path clears the target: a higher threshold might reach further
    ],
)
def test_recall_at_precision_reads_the_path_at_the_target(target, expected_recall, lower_bound):
    path = [(0.95, 0.80), (0.90, 0.85), (0.80, 0.90)]
    recall, bounded = recall_at_precision(path, target)
    assert recall == pytest.approx(expected_recall)
    assert bounded is lower_bound


def test_recall_at_precision_is_nan_when_the_target_is_never_reached():
    recall, bounded = recall_at_precision([(0.95, 0.80), (0.90, 0.85)], 0.99)
    assert math.isnan(recall) and bounded is False


def test_recall_at_precision_takes_the_best_feasible_point_of_a_non_monotone_path():
    recall, bounded = recall_at_precision([(0.90, 0.50), (0.80, 0.60), (0.92, 0.70), (math.nan, 0.99)], 0.85)
    assert recall == pytest.approx(0.70)
    assert bounded is True


def test_best_thresholds_pick_the_highest_f1_per_system_and_level():
    best = best_thresholds(_sweep())
    assert best.scrubber.tolist() == ["radar_ckpts_781"] * 2 + ["radar_ckpts_1562"] * 2 + ["pii_radar"] * 2
    expected = _sweep().query("benchmark == @POOLED_BENCHMARK").groupby(["scrubber", "level"]).f1.max()
    for row in best.itertuples():
        assert row.f1 == pytest.approx(expected[(row.scrubber, row.level)])


def test_matched_precision_reads_every_system_at_the_reference_precision():
    sweep = _sweep()
    targets = {"token": 0.85, "span": 0.85}
    frame = matched_precision(sweep, targets)
    assert frame.scrubber.tolist()[::2] == ["radar_ckpts_781", "radar_ckpts_1562", "pii_radar"]
    assert str(frame["step"].dtype) == "Int64"
    # radar_ckpts_781 (rank 2): (0.93, 0.82) at 0.5, (0.83, 0.87) at 0.9 -> crosses 0.85 at recall 0.86.
    first = frame[frame.scrubber.eq("radar_ckpts_781") & frame.level.eq("span")].iloc[0]
    assert first.recall == pytest.approx(0.86)
    assert first.fnr == pytest.approx(0.14)
    assert not first.lower_bound


def test_curve_table_has_one_row_per_system_in_step_order():
    table = curve_table(_sweep(), 0.9)
    assert table.index.tolist() == ["radar_ckpts_781", "radar_ckpts_1562", "pii_radar"]
    steps = table[("", "Step")]
    assert steps.tolist()[:2] == [781, 1562] and pd.isna(steps.iloc[2])
    assert ("Span", "Recall") in table.columns and ("Token", "F1") in table.columns
    assert table.loc["radar_ckpts_781", ("Span", "Recall")] == pytest.approx(0.87)
    with pytest.raises(ValueError, match="No sweep rows"):
        curve_table(_sweep(), 0.7)


def test_sweep_systems_stacks_every_system_with_its_step(monkeypatch):
    calls = []

    def fake_sweep_frame(results_by_threshold, system, **kwargs):
        calls.append((system, kwargs))
        return pd.DataFrame({"scrubber": [system], "copy_threshold": [0.9]})

    monkeypatch.setattr(radar_checkpoints, "sweep_frame", fake_sweep_frame)
    frame = radar_checkpoints.sweep_systems({0.9: []}, SYSTEMS, mode="strict")
    assert frame.scrubber.tolist() == ["radar_ckpts_781", "radar_ckpts_1562", "pii_radar"]
    assert frame["step"].tolist()[:2] == [781, 1562] and pd.isna(frame["step"].iloc[2])
    assert all(kwargs == {"mode": "strict"} for _, kwargs in calls)


def test_figures_draw_from_the_stacked_sweep():
    sweep = _sweep()
    figures = [
        radar_checkpoints.curve_figure(sweep, 0.9, references=["pii_radar"]),
        radar_checkpoints.benchmark_recall_figure(sweep, 0.9, references=["pii_radar"]),
        radar_checkpoints.tradeoff_figure(sweep, references=["pii_radar"], marked_threshold=0.9),
    ]
    for figure in figures:
        assert len(figure.axes) >= 2
        plt.close(figure)


# --- Replacement quality per checkpoint ------------------------------------------------------------------


def _pooled_outcomes() -> pd.DataFrame:
    """`Outcomes.pooled`'s layout: systems (and `gold`) as the index, category shares and `n` as columns."""
    return pd.DataFrame(
        {"placeholder": [0.0, 0.0, 0.0, 0.001], "invalid": [0.10, 0.08, 0.07, 0.06],
         "valid": [0.90, 0.92, 0.93, 0.94], "n": [100, 110, 120, 130]},
        index=pd.Index(["radar_ckpts_1562", "pii_radar", "radar_ckpts_781", "gold"], name="scrubber"),
    )


def test_checkpoint_rows_keep_the_checkpoints_in_step_order():
    rows = radar_checkpoints.checkpoint_rows(_pooled_outcomes())
    assert rows.index.tolist() == ["radar_ckpts_781", "radar_ckpts_1562"]
    assert rows["step"].tolist() == [781, 1562]
    assert rows.loc["radar_ckpts_781", "valid"] == pytest.approx(0.93)
    with pytest.raises(ValueError, match="No checkpoint rows"):
        radar_checkpoints.checkpoint_rows(_pooled_outcomes().loc[["gold"]])


def test_conditioning_rows_and_kind_columns_reshape_per_system_tables():
    def own(exact: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"exact": [exact, exact - 0.1], "unrelated": [1 - exact, 1.1 - exact], "n": [10, 20]},
            index=pd.Index(["EMAIL", "all"], name="label"),
        )

    tables = {"radar_ckpts_781": own(0.9), "pii_radar": own(0.8)}
    pooled = radar_checkpoints.conditioning_rows(tables, label="all")
    assert pooled.index.tolist() == ["radar_ckpts_781", "pii_radar"]
    assert pooled.loc["radar_ckpts_781", "exact"] == pytest.approx(0.8)
    columns = radar_checkpoints.kind_columns(tables, "exact")
    assert columns.index.tolist() == ["EMAIL", "all"]
    assert columns.loc["EMAIL", "pii_radar"] == pytest.approx(0.8)
    with pytest.raises(ValueError, match="holds a 'PHONE' row"):
        radar_checkpoints.conditioning_rows(tables, label="PHONE")


def test_replacement_figures_draw_checkpoints_and_references():
    pooled = _pooled_outcomes()
    lines = radar_checkpoints.step_lines_figure(
        pooled, ("valid", "invalid"), references=("pii_radar", "gold"),
        names={"gold": "Ground Truth"}, title="pooled")
    by_kind = pd.DataFrame(
        {"radar_ckpts_781": [0.9, 0.8], "radar_ckpts_1562": [0.92, 0.85], "pii_radar": [0.95, 0.9],
         "gold": [0.98, float("nan")]},
        index=pd.Index(["EMAIL", "all"], name="label"),
    )
    panels = radar_checkpoints.kind_panels_figure(
        by_kind, ["EMAIL", "PHONE", "all"], references=("pii_radar", "gold"), kind_name=str.title)
    assert [axis.get_title() for axis in panels.axes if axis.get_visible()] == ["Email", "All"]
    for figure in (lines, panels):
        plt.close(figure)
    with pytest.raises(ValueError, match="At most"):
        radar_checkpoints.step_lines_figure(pooled, ("valid",), references=("a", "b", "c", "d"))
