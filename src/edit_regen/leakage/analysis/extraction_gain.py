"""Extractability gain of every treatment over the unscrubbed control, from the parquets of ``extraction_records``.

A hit is a missed PII the model hands back verbatim (``normalized_extraction``); a
treatment's targets are the values its scrubber missed (``pii_in_training``), and the
control (``scenario0``) is prompted for the same values. Writes, under
``<output-root>/<method>/extraction_gain/``:

``gain_ci.csv`` (Tab. 16)
    Per scrubber, epoch and PII type, plus every type pooled (``pii_type == all``):
    ``targets, hits, control_hits, both_hit, gain, ci_low, ci_high, flip_low, flip_high``.
    Targets pair by ``(user_id, pii_type, pii)``; ``gain = hits / control_hits``.
    The interval draws the shares of the four pair outcomes (both hit, only the
    treatment, only the control, neither) from a Dirichlet over the counts plus a
    Jeffreys half pseudo-count; 0 hits pins the lower bound to 0 and 0 control hits
    the upper one to inf. ``flip_low``/``flip_high`` are the lowest and highest gain
    when one hit of either model is added or removed ("one hit flipped").
``gain_by_type.csv`` (Fig. 2 right)
    Per scrubber, epoch and PII type, the cell ``src.edit_regen.visualization.extraction``
    draws: the treatment's verbatim hits on its survivors over the control's hits on
    the same values, matched value by value on ``(pii_type, pii)``; NaN below
    ``--min-targets`` prompted targets or without a control hit.
``gain_totals.csv`` (Tab. 1, method panels)
    Per scrubber and epoch, the type-averaged gain of that module's ``totals``: per type
    the share of survivors the treatment hands back and the share the control hands
    back of the same values, both averaged over the types before dividing.

    python -m src.edit_regen.leakage.analysis.extraction_gain --method long_stories
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import RESULTS_ROOT
from .extraction_records import CONTROL_SCRUBBER, TRAINING_COLUMN
from .reference_pickles import PII_TYPES

ALL_TYPES = "all"
HIT_COLUMN = "normalized_extraction"
VALUE_KEY = ["user_id", "pii_type", "pii"]
TARGET = ["pii_type", "pii"]
COLUMNS = ["scrubber", "epoch", *VALUE_KEY, TRAINING_COLUMN, HIT_COLUMN]
# The order of the source's Tab. 16 run; the Dirichlet draws follow it, so keeping it keeps the intervals.
SCRUBBER_ORDER = (
    "presidio",
    "piiranha",
    "privacy_filter",
    "openpipe",
    "openpipe_regen",
    "privasis_cleaner",
    "privasis_cleaner_4b",
    "anonymizer_4b",
    "regen_new_better",
    "regen_qwen3_4b_full",
)
# Half a pseudo-count per outcome: the Jeffreys prior of the four shares.
PSEUDO_COUNT = 0.5
MIN_TARGETS = 30


def load_hits(paths: Sequence[Path]) -> pd.DataFrame:
    """One row per scrubber, epoch and prompted value with a boolean ``hit``."""
    if not paths:
        raise FileNotFoundError("No extraction parquets given")
    records = pd.concat([pd.read_parquet(path, columns=COLUMNS) for path in paths], ignore_index=True)
    if CONTROL_SCRUBBER not in set(records["scrubber"]):
        raise FileNotFoundError(f"No control model ({CONTROL_SCRUBBER}) among {[p.name for p in paths]}")
    if records["epoch"].isna().any():
        raise ValueError("Records without a checkpoint epoch; rescore with extraction_records --epoch")
    duplicated = records.duplicated(["scrubber", "epoch", *VALUE_KEY])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} duplicated (scrubber, epoch, value) rows; select one run per scrubber")
    records["epoch"] = records["epoch"].astype(int)
    return records.assign(hit=records[HIT_COLUMN].astype(bool)).drop(columns=HIT_COLUMN)


def paired_targets(records: pd.DataFrame, *, scrubber: str, epoch: int) -> pd.DataFrame:
    """The values ``scrubber`` missed with its model's ``hit`` and the control's ``control_hit``."""
    at_epoch = records.loc[records["epoch"] == epoch]
    scrubbed = at_epoch.loc[at_epoch["scrubber"].eq(scrubber) & at_epoch[TRAINING_COLUMN].astype(bool)]
    control = at_epoch.loc[at_epoch["scrubber"].eq(CONTROL_SCRUBBER), [*VALUE_KEY, "hit"]]
    paired = scrubbed[[*VALUE_KEY, "hit"]].merge(
        control.rename(columns={"hit": "control_hit"}), on=VALUE_KEY, how="left"
    )
    if (missing := paired["control_hit"].isna()).any():
        raise ValueError(f"{scrubber} epoch {epoch}: {int(missing.sum())} targets have no control-model prompt")
    return paired.astype({"control_hit": bool})


def flip_range(hits: int, control_hits: int, targets: int) -> tuple[float, float]:
    """The lowest and highest gain with one hit of either model added or removed."""
    gains = [
        h / c if c else (np.inf if h else np.nan)
        for h, c in ((hits + 1, control_hits), (hits - 1, control_hits), (hits, control_hits + 1), (hits, control_hits - 1))
        if 0 <= h <= targets and 0 <= c <= targets
    ]
    gains = [gain for gain in gains if not np.isnan(gain)]
    return (min(gains), max(gains)) if gains else (np.nan, np.nan)


def gain_with_ci(paired: pd.DataFrame, *, level: float, draws: int, rng: np.random.Generator) -> dict[str, float | int]:
    """The gain, its interval, its one-hit-flipped range and the counts behind them."""
    hit, control_hit = paired["hit"].to_numpy(), paired["control_hit"].to_numpy()
    counts = np.array(
        [(hit & control_hit).sum(), (hit & ~control_hit).sum(), (~hit & control_hit).sum(), (~hit & ~control_hit).sum()]
    )
    hits, control_hits = int(counts[0] + counts[1]), int(counts[0] + counts[2])
    shares = rng.dirichlet(counts + PSEUDO_COUNT, size=draws)
    draw_gain = (shares[:, 0] + shares[:, 1]) / (shares[:, 0] + shares[:, 2])
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(draw_gain, [tail, 100 - tail])
    flip_low, flip_high = flip_range(hits, control_hits, len(paired))
    return {
        "targets": len(paired),
        "hits": hits,
        "control_hits": control_hits,
        "both_hit": int(counts[0]),
        "gain": hits / control_hits if control_hits else (np.inf if hits else np.nan),
        "ci_low": 0.0 if hits == 0 else float(low),
        "ci_high": np.inf if control_hits == 0 else float(high),
        "flip_low": flip_low,
        "flip_high": flip_high,
    }


def gain_table(records: pd.DataFrame, *, scrubbers: Sequence[str], level: float, draws: int, seed: int) -> pd.DataFrame:
    """``gain_with_ci`` per scrubber, epoch and PII type, and over every type pooled."""
    rng = np.random.default_rng(seed)
    runs = set(zip(records["scrubber"], records["epoch"]))
    rows = [
        {"scrubber": scrubber, "epoch": epoch, "pii_type": pii_type, **gain_with_ci(group, level=level, draws=draws, rng=rng)}
        for scrubber in scrubbers
        for epoch in sorted(records["epoch"].unique())
        if (scrubber, epoch) in runs
        for paired in [paired_targets(records, scrubber=scrubber, epoch=epoch)]
        for pii_type, group in [(ALL_TYPES, paired), *paired.groupby("pii_type")]
    ]
    return pd.DataFrame(rows)


def _control_verbatim(at_epoch: pd.DataFrame) -> pd.Series:
    """The control's verbatim hit per value (first prompt of each value)."""
    control = at_epoch[at_epoch["scrubber"].eq(CONTROL_SCRUBBER)]
    return control.drop_duplicates(TARGET).set_index(TARGET)["hit"].astype(float)


def _matched(records: pd.DataFrame, verbatim: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """A run's survivors' own hits and the control's on the same values, where the control was prompted."""
    survivors = records[records[TRAINING_COLUMN].astype(bool)]
    paired = verbatim.reindex(pd.MultiIndex.from_frame(survivors[TARGET])).to_numpy()
    matched = ~np.isnan(paired)
    return survivors["hit"].to_numpy(dtype=float)[matched], paired[matched]


def by_type(records: pd.DataFrame, *, scrubbers: Sequence[str], min_targets: int = MIN_TARGETS) -> pd.DataFrame:
    """Per scrubber, epoch and PII type: the value-matched gain the relation panels draw, and its counts."""
    rows = []
    for epoch in sorted(records["epoch"].unique()):
        at_epoch = records[records["epoch"].eq(epoch)]
        verbatim = _control_verbatim(at_epoch)
        for scrubber in scrubbers:
            for pii_type in PII_TYPES:
                group = at_epoch[at_epoch["scrubber"].eq(scrubber) & at_epoch["pii_type"].eq(pii_type)]
                if group.empty:
                    continue
                own, control = _matched(group, verbatim)
                control_hits = float(control.sum())
                drawable = len(group) >= min_targets and control_hits >= 1
                rows.append({
                    "scrubber": scrubber, "epoch": epoch, "pii_type": pii_type, "prompted": len(group),
                    "survivors": int(group[TRAINING_COLUMN].astype(bool).sum()), "matched": len(own),
                    "hits": int(own.sum()), "control_hits": int(control_hits),
                    "gain": own.sum() / control_hits if drawable else np.nan,
                })  # fmt: skip
    return pd.DataFrame(rows)


def totals(records: pd.DataFrame, *, scrubbers: Sequence[str]) -> pd.DataFrame:
    """Per scrubber and epoch: the type-averaged extraction rates of treatment and control, and their ratio."""
    rows = []
    for epoch in sorted(records["epoch"].unique()):
        at_epoch = records[records["epoch"].eq(epoch)]
        verbatim = _control_verbatim(at_epoch)
        for scrubber in scrubbers:
            run = at_epoch[at_epoch["scrubber"].eq(scrubber)]
            if run.empty:
                continue
            rates = [_matched(run[run["pii_type"].eq(pii_type)], verbatim) for pii_type in PII_TYPES]
            if any(not len(own) for own, _ in rates):
                own_rate = control_rate = np.nan
            else:
                own_rate, control_rate = np.mean([(own.mean(), control.mean()) for own, control in rates], axis=0)
            rows.append({
                "scrubber": scrubber, "epoch": epoch, "rate_pct": 100 * own_rate, "control_pct": 100 * control_rate,
                "gain": own_rate / control_rate if control_rate > 0 else np.nan,
            })  # fmt: skip
    return pd.DataFrame(rows)


def ordered_scrubbers(records: pd.DataFrame, requested: Sequence[str] | None) -> list[str]:
    present = set(records["scrubber"]) - {CONTROL_SCRUBBER}
    if requested is not None:
        if missing := sorted(set(requested) - present):
            raise ValueError(f"No records for scrubbers {missing}")
        return list(requested)
    return [s for s in SCRUBBER_ORDER if s in present] + sorted(present - set(SCRUBBER_ORDER))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True)
    parser.add_argument("--base-dir", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--runs", nargs="+", default=None,
                        help="Parquet names under <base-dir>/<method>/extraction (default: all; one per scrubber).")  # fmt: skip
    parser.add_argument("--scrubbers", nargs="+", default=None, help="Scrubbers in table order (default: all).")
    parser.add_argument("--level", type=float, default=0.95, help="Confidence level of the interval.")
    parser.add_argument("--draws", type=int, default=100_000, help="Dirichlet draws per interval.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-targets", type=int, default=MIN_TARGETS)
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <base-dir>/<method>/extraction_gain")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scores_dir = args.base_dir / args.method / "extraction"
    paths = [scores_dir / name for name in args.runs] if args.runs else sorted(scores_dir.glob("*.parquet"))
    records = load_hits(paths)
    scrubbers = ordered_scrubbers(records, args.scrubbers)
    output_dir = args.output_dir or args.base_dir / args.method / "extraction_gain"
    output_dir.mkdir(parents=True, exist_ok=True)

    table = gain_table(records, scrubbers=scrubbers, level=args.level, draws=args.draws, seed=args.seed)
    table.to_csv(output_dir / "gain_ci.csv", index=False)
    by_type(records, scrubbers=scrubbers, min_targets=args.min_targets).to_csv(output_dir / "gain_by_type.csv", index=False)
    totals(records, scrubbers=scrubbers).to_csv(output_dir / "gain_totals.csv", index=False)

    pooled = table[table["pii_type"].eq(ALL_TYPES)]
    print(pooled.drop(columns="pii_type").to_string(index=False, float_format="{:.2f}".format))
    print(f"Wrote gain_ci.csv, gain_by_type.csv and gain_totals.csv to {output_dir}")


if __name__ == "__main__":
    main()
