"""Masking coverage over the copy-threshold grid, per system: best thresholds and the matched-precision comparison.

`notebooks/benchmark_eval_ablations.ipynb` re-reads every system's source gate at each threshold of
`mask_coverage_sweep.COPY_THRESHOLD_GRID`, pooled by `mask_coverage_sweep.sweep_frame`, so every number here is a cell
the masking tables would print. `radar_ckpts_<step>` tags (`scrubber_names.RADAR_CHECKPOINT_TAGS`) carry their
training step.

A system that edits more at a fixed threshold buys recall with precision, so a lower FNR at one threshold may only be a
shifted operating point. Raising the copy threshold selects a superset of the tokens, so each system traces a
precision-recall path over the grid; reading every path at the same precision compares the systems at one operating
point (`matched_precision`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from typing import Final

import pandas as pd

from ..common.scrubber_names import RADAR_CHECKPOINT_PREFIX
from .mask_coverage_sweep import METRICS, POOLED_BENCHMARK, sweep_frame

STEP: Final = "step"


def checkpoint_step(system: str) -> int | None:
    """The training step a `radar_ckpts_<step>` tag names; None for any other system."""
    if not system.startswith(RADAR_CHECKPOINT_PREFIX):
        return None
    return int(system.removeprefix(RADAR_CHECKPOINT_PREFIX))


def system_order(systems: Iterable[str]) -> list[str]:
    """Checkpoints by training step first, then every other system by name."""
    return sorted(
        set(systems), key=lambda system: (checkpoint_step(system) is None, checkpoint_step(system) or 0, system)
    )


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


def _in_system_order(frame: pd.DataFrame) -> pd.DataFrame:
    order = {system: rank for rank, system in enumerate(system_order(frame.scrubber))}
    return frame.assign(_order=frame.scrubber.map(order)).sort_values(["_order", "level"]).drop(columns="_order")


def best_thresholds(sweep: pd.DataFrame, *, benchmark: str = POOLED_BENCHMARK) -> pd.DataFrame:
    """Per (system, level): the grid threshold with the highest F1, and its precision, recall and F1."""
    rows = sweep[sweep.benchmark.eq(benchmark)].dropna(subset=["f1"])
    if rows.empty:
        raise ValueError(f"No scored sweep rows for {benchmark!r}")
    best = _in_system_order(rows.loc[rows.groupby(["scrubber", "level"]).f1.idxmax()])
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
    return _in_system_order(pd.DataFrame(rows)).astype({STEP: "Int64"}).reset_index(drop=True)
