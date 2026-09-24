"""Extraction visuals: PII detection rate against extraction gain, from pii_masker's attack records.

The input boundary is that project's parquet dump: one row per prompted PII
target per checkpoint, carrying whether the value stood in the model's training
text (``pii_in_training``) and whether the continuation reproduced it verbatim
(``normalized_extraction``). Nothing is re-inferred. **Extraction gain** is the
share of a treatment's surviving values its model hands back verbatim over the
share the unscrubbed model hands back of the *same* values, matched value by
value because the corpus shares values across people. Counts come from single
runs, so the figure carries no error bars.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from .paper import DataError, LiveFiles, PaperPlot, PaperStyle, figure, rc
from .relation import (
    BASELINE_STRATEGY,
    REFERENCE,
    STRATEGY_ALIASES,
    TREATMENT,
    draw,
    parse_detection_rates,
    select,
    with_detection,
)
from .style import PII_ORDER, paper_style

# Nothing comes back before epoch 15 and almost everything by 20, the attack's result.
EPOCH = 20
REQUIRED = (
    "scrubber",
    "dataset",
    "pii_type",
    "pii",
    "epoch",
    "pii_in_training",
    "normalized_extraction",
)
# A target is the value itself, not the person.
TARGET = ["pii_type", "pii"]
SURVIVOR, VERBATIM = "pii_in_training", "normalized_extraction"
# Fewer prompted targets than this is too thin a cell to divide.
MIN_TARGETS = 30


def _records(raw):
    frame = pd.read_parquet(io.BytesIO(raw))
    if missing := set(REQUIRED) - set(frame):
        raise DataError(f"Extraction records are missing columns: {sorted(missing)}")
    frame = frame[list(REQUIRED)].copy()
    if frame.empty or frame[[SURVIVOR, VERBATIM]].isna().any().any():
        raise DataError("Extraction records must have nonempty, complete survivor/verbatim flags")
    for flag in (SURVIVOR, VERBATIM):
        frame[flag] = frame[flag].astype(bool)
    frame["epoch"] = pd.to_numeric(frame.epoch, errors="raise").astype(int)
    if frame.scrubber.nunique() != 1:
        raise DataError(f"One run per file; {sorted(frame.scrubber.unique())} share this one")
    # The same fold the MIA family applies, so one treatment keeps one name across both.
    frame["scrubber"] = frame.scrubber.map(lambda name: STRATEGY_ALIASES.get(name, name))
    return frame


class ExtractionData(LiveFiles):
    """Lazy live-file reader of the attack runs and the detection-rate file the MIA family reads."""

    def records(self, parquet):
        return self.read(parquet, _records)

    def detection(self):
        return self.read(self.config["detection_rates"], parse_detection_rates)


def _cell(group, baseline, *, min_targets):
    """One (strategy, PII type) point: the gain and the counts behind it.

    The treatment's verbatim hits on its survivors over the unscrubbed model's
    hits on those same values, so a value's own extractability cancels.
    """
    survivors = group[group[SURVIVOR]]
    hits = survivors[VERBATIM].to_numpy(dtype=float)
    paired = baseline.reindex(pd.MultiIndex.from_frame(survivors[TARGET]))
    matched = paired.notna().to_numpy()
    baseline_hits = float(np.nansum(paired.to_numpy(dtype=float)))
    # A denominator of no hits leaves the ratio undefined, never infinite.
    drawable = len(group) >= min_targets and baseline_hits >= 1
    return {
        "prompted": len(group),
        "survivors": len(survivors),
        "matched": int(matched.sum()),
        "hits": int(hits.sum()),
        "baseline_hits": int(baseline_hits),
        "gain": float(hits[matched].sum()) / baseline_hits if drawable else np.nan,
    }


def points(
    data,
    *,
    runs,
    reference_runs=(),
    strategies="all",
    epoch=EPOCH,
    pii_types=PII_ORDER,
    min_targets=MIN_TARGETS,
):
    """One row per layer, strategy and PII type: the extraction gain, its counts and the detection rate.

    ``runs`` are the treatment layer's parquet files, one model each, among them
    the unscrubbed run every gain divides by; ``reference_runs`` are the
    reference layer's, over the same denominator.
    """
    if int(epoch) != epoch or epoch < 0 or int(min_targets) != min_targets or min_targets < 0:
        raise ValueError("epoch and min_targets must be nonnegative integers")
    runs, reference_runs = list(runs), list(reference_runs)
    if shared := set(runs) & set(reference_runs):
        raise DataError(f"{sorted(shared)} is both drawn and in the reference layer")
    frame = pd.concat(
        [data.records(run).assign(run=run) for run in [*runs, *reference_runs]],
        ignore_index=True,
    )
    # One corpus at a time: two fills draw different values for different people.
    if frame.dataset.nunique() != 1:
        raise DataError(f"Runs span corpora {sorted(frame.dataset.unique())}; select one per figure")
    corpus = str(frame.dataset.iloc[0])
    frame = frame[frame.epoch.eq(epoch)]
    if frame.empty:
        raise DataError(f"No records at epoch {epoch}")
    frame = select(frame, "pii_type", list(pii_types))
    baseline = frame[frame.scrubber.eq(BASELINE_STRATEGY)]
    if baseline.empty:
        raise DataError(f"No {BASELINE_STRATEGY} run among the selected ones; it is every gain's denominator")
    verbatim = baseline.drop_duplicates(TARGET).set_index(TARGET)[VERBATIM].astype(float)
    rows = [
        {
            "corpus": corpus,
            "layer": REFERENCE if group.run.iloc[0] in reference_runs else TREATMENT,
            "strategy": strategy,
            "pii_type": pii_type,
            **_cell(group, verbatim, min_targets=min_targets),
        }
        for (strategy, pii_type), group in frame.groupby(["scrubber", "pii_type"], sort=False)
    ]
    result = pd.DataFrame(rows)
    if (both := result.groupby("strategy").layer.nunique()).gt(1).any():
        raise DataError(f"{sorted(both[both > 1].index)} is both drawn and in the reference layer")
    # The unscrubbed arm is not drawn: its point is 0% detection and gain 1.0 by
    # construction, the dashed line; a list naming it puts it back.
    treatment = result[result.layer.eq(TREATMENT)]
    if strategies == "all":
        treatment = treatment[treatment.strategy.ne(BASELINE_STRATEGY)]
    else:
        treatment = select(treatment, "strategy", strategies)
    reference = result[result.layer.eq(REFERENCE) & result.strategy.ne(BASELINE_STRATEGY)]
    return with_detection(pd.concat([treatment, reference], ignore_index=True), data.detection())


def plot(data, *, style=None, ax=None, **options):
    """Detection rate against extraction gain, on a log axis by default since the gain is a ratio."""
    frame = points(data, **options)
    style = style or PaperStyle(width_pt=260, yscale="log", legend="inside")
    with paper_style(style.dpi), rc(style):
        if ax is None:
            _, (ax,) = figure(style)
        entries = draw(ax, frame, style, ylabel="Extraction Gain")
    return PaperPlot(ax.figure, [ax], frame, entries, style)
