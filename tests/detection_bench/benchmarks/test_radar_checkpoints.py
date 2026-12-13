"""The per-system views of the masking-coverage sweep: step order, best thresholds, matched precision."""

import math

import pandas as pd
import pytest

from src.detection_bench.benchmarks import radar_checkpoints
from src.detection_bench.benchmarks.mask_coverage_sweep import POOLED_BENCHMARK
from src.detection_bench.benchmarks.radar_checkpoints import (
    best_thresholds,
    checkpoint_step,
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


def test_at_threshold_refuses_a_threshold_off_the_grid():
    assert radar_checkpoints.at_threshold(_sweep(), 0.9).copy_threshold.eq(0.9).all()
    with pytest.raises(ValueError, match="No sweep rows"):
        radar_checkpoints.at_threshold(_sweep(), 0.7)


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
