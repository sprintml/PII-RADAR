"""Extraction visuals: PII detection rate against extractability gain, from pii_masker's attack records.

The input boundary is that project's parquet dump: one row per prompted PII
target per checkpoint, carrying whether the value stood in the model's training
text (``pii_in_training``) and whether the continuation reproduced it verbatim
(``normalized_extraction``). Nothing is re-inferred. **Extractability gain** is the
share of a treatment's surviving values its model hands back verbatim over the
share the unscrubbed model hands back of the *same* values, matched value by
value because the corpus shares values across people. Runs are one parquet file
per model; counts come from single runs, so the figure carries no error bars.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import methods, panels
from .data import (
    BASELINE_STRATEGY,
    HALVES,
    REFERENCE,
    TREATMENT,
    DataError,
    LiveFiles,
    corpus,
    select,
    strategy,
    with_detection,
)
from .paper import Kind, plot_kind
from .style import PII_ORDER

# Nothing comes back before epoch 15 and almost everything by 20, the attack's result.
EPOCH = 20
REQUIRED = ("scrubber", "dataset", "pii_type", "pii", "epoch", "pii_in_training", "normalized_extraction")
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
    # Data written before the rename names the corpus by its legacy name.
    frame["dataset"] = frame.dataset.map(corpus)
    if frame.scrubber.nunique() != 1:
        raise DataError(f"One run per file; {sorted(frame.scrubber.unique())} share this one")
    # The same fold the MIA reader applies, so one treatment keeps one name across both;
    # a random-selection run names the scrubber whose detection rate it removes at.
    frame["scrubber"] = frame.scrubber.str.removeprefix("random_").map(strategy)
    return frame


class Reader(LiveFiles):
    """Lazy live-file reader of the attack runs and the detection-rate file the MIA reader reads."""

    def records(self, parquet):
        return self.read(parquet, _records)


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


def _load(data, runs, reference_runs, *, epoch, pii_types):
    """The selected records at ``epoch``, their corpus, and the unscrubbed run's verbatim hit per value."""
    if int(epoch) != epoch or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    runs, reference_runs = list(runs), list(reference_runs)
    if shared := set(runs) & set(reference_runs):
        raise DataError(f"{sorted(shared)} is both drawn and in the reference layer")
    frame = pd.concat(
        [
            data.records(run).assign(run=run, layer=REFERENCE if run in reference_runs else TREATMENT)
            for run in [*runs, *reference_runs]
        ],
        ignore_index=True,
    )
    # One corpus at a time: two fills draw different values for different people.
    if frame.dataset.nunique() != 1:
        raise DataError(f"Runs span corpora {sorted(frame.dataset.unique())}; select one per figure")
    frame = frame[frame.epoch.eq(epoch)]
    if frame.empty:
        raise DataError(f"No records at epoch {epoch}")
    frame = select(frame, "pii_type", list(pii_types))
    baseline = frame[frame.scrubber.eq(BASELINE_STRATEGY)]
    if baseline.empty:
        raise DataError(f"No {BASELINE_STRATEGY} run among the selected ones; it is every gain's denominator")
    verbatim = baseline.drop_duplicates(TARGET).set_index(TARGET)[VERBATIM].astype(float)
    return frame, str(frame.dataset.iloc[0]), verbatim


def _matched(records, verbatim):
    """A run's survivors' own verbatim hits and the unscrubbed run's on the same values, where it was prompted."""
    survivors = records[records[SURVIVOR]]
    paired = verbatim.reindex(pd.MultiIndex.from_frame(survivors[TARGET])).to_numpy()
    matched = ~np.isnan(paired)
    return survivors[VERBATIM].to_numpy(dtype=float)[matched], paired[matched]


def points(data, *, runs, reference_runs=(), strategies="all", epoch=EPOCH, pii_types=PII_ORDER,
           min_targets=MIN_TARGETS):  # fmt: skip
    """One row per layer, strategy and PII type: the extractability gain, its counts and the detection rate.

    ``runs`` are the treatment layer's parquet files, one model each, among them
    the unscrubbed run every gain divides by; ``reference_runs`` are the
    reference layer's, over the same denominator. A cell needs ``min_targets``
    prompted targets and at least one unscrubbed hit to be drawn.
    """
    if int(min_targets) != min_targets or min_targets < 0:
        raise ValueError("min_targets must be a nonnegative integer")
    frame, corpus, verbatim = _load(data, runs, reference_runs, epoch=epoch, pii_types=pii_types)
    rows = [
        {
            "corpus": corpus,
            "layer": group.layer.iloc[0],
            "strategy": name,
            "pii_type": pii_type,
            **_cell(group, verbatim, min_targets=min_targets),
        }
        for (_, name, pii_type), group in frame.groupby(["layer", "scrubber", "pii_type"], sort=False)
    ]
    result = pd.DataFrame(rows)
    # The unscrubbed arm is not drawn: its point is 0% detection and gain 1.0 by
    # construction, the dashed line; a list naming it puts it back.
    treatment = result[result.layer.eq(TREATMENT)]
    if strategies == "all":
        treatment = treatment[treatment.strategy.ne(BASELINE_STRATEGY)]
    else:
        treatment = select(treatment, "strategy", strategies)
    reference = result[result.layer.eq(REFERENCE) & result.strategy.ne(BASELINE_STRATEGY)]
    return with_detection(pd.concat([treatment, reference], ignore_index=True), data.detection())


def totals(data, *, runs, epoch=EPOCH, pii_types=PII_ORDER):
    """One row per run, in run order: the gain of the extraction rate averaged over every PII type.

    Per type, the rate is the share of the survivors the model hands back and the
    unscrubbed rate the share its model hands back of those same values; both
    average over the types before dividing, as the MIA totals do. The unscrubbed
    run is the denominator and has no row.
    """
    frame, corpus, verbatim = _load(data, runs, (), epoch=epoch, pii_types=pii_types)
    rows = []
    for run in runs:
        records = frame[frame.run.eq(run)]
        if records.scrubber.iloc[0] == BASELINE_STRATEGY:
            continue
        rates = []
        for pii_type in pii_types:
            own, unscrubbed = _matched(records[records.pii_type.eq(pii_type)], verbatim)
            if not len(own):
                raise DataError(f"{run} has no surviving {pii_type} the unscrubbed run was prompted with")
            rates.append((own.mean(), unscrubbed.mean()))
        own, unscrubbed = np.mean(rates, axis=0)
        rows.append({
            "corpus": corpus, "strategy": records.scrubber.iloc[0],
            "rate_pct": 100 * own, "baseline_pct": 100 * unscrubbed,
            "gain": own / unscrubbed if unscrubbed > 0 else np.nan,
        })  # fmt: skip
    return pd.DataFrame(rows)


def attacks(data, *, runs, half, epoch=EPOCH, pii_types=PII_ORDER, min_targets=MIN_TARGETS):
    """One row per strategy and PII type: one half of the gain as a verbatim extraction rate, and the rate.

    The scrubbed half is the share of a treatment's survivors its model hands
    back, the unscrubbed half the share the unscrubbed model hands back of those
    same values; the unscrubbed run's own row, at no detection, is both.
    """
    if half not in HALVES:
        raise ValueError(f"half must be one of {sorted(HALVES)}")
    frame, corpus, verbatim = _load(data, runs, (), epoch=epoch, pii_types=pii_types)
    rows = []
    for (name, pii_type), group in frame.groupby(["scrubber", "pii_type"], sort=False):
        own, unscrubbed = _matched(group, verbatim)
        drawable = len(group) >= min_targets and len(own) > 0
        score = (own if half == "scrubbed" else unscrubbed).mean() if drawable else np.nan
        rows.append({"corpus": corpus, "strategy": name, "pii_type": pii_type, "layer": TREATMENT,
                     "survivors": len(own), "score": 100 * score, "score_sd": np.nan})  # fmt: skip
    return with_detection(pd.DataFrame(rows), data.detection())


def method_gains(data, *, runs, epoch=EPOCH, pii_types=PII_ORDER):
    """One row per method: its detection rate averaged over the PII types and its gain of ``totals``.

    Every survivor counts towards the detection rate's types, however few were prompted.
    """
    scores = attacks(data, runs=runs, half="scrubbed", epoch=epoch, pii_types=pii_types, min_targets=0)
    gains = totals(data, runs=runs, epoch=epoch, pii_types=pii_types)[["strategy", "gain"]]
    return methods.with_gains(methods.averages(scores), gains)


KINDS = {
    "relation": Kind(points, panels.relation, "Extractability Gain"),
    "attack": Kind(attacks, panels.attack, "Extraction on {half} (%)"),
    "method_gain": Kind(method_gains, methods.draw, "Extractability Gain", fixed={"value": "gain"}),
}


def plot(data, **options):
    """One panel of ``KINDS`` (``paper.plot_kind``); ``kind`` defaults to the detection-gain relation."""
    return plot_kind(KINDS, data, **options)
