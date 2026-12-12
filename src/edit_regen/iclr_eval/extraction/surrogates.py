# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

import pandas as pd
from .bits import pool_bits
from .rates import RUN_KEY
from .runs import SIMILARITY_COLUMN
from .tables import AVAILABLE_KBIT, CHECKPOINT_COLUMN, EXTRACTED_KBIT, FNR, SHARE, TYPE_COLUMN, VERBATIM, kbit_summary, last_checkpoint
DISTINCT_SURROGATES = 'distinct surrogates'
ORIGIN_COLUMN = 'origin'
REAL, SURROGATE_VALUE = ('real', 'surrogate')
FN_READING = 'false negatives'
ALL_READING = 'false negatives + surrogates'
DISTINCT_READING = 'false negatives + distinct surrogates'
UNGROUPED = ''
SENSITIVE_SHARE = 'sensitive share %'
READING_COLUMNS = (AVAILABLE_KBIT, EXTRACTED_KBIT, SHARE)

def pool_bits_by_scrubber(records: pd.DataFrame) -> dict[str, dict[str, float]]:
    """The pool-wide bits (`bits.pool_bits`: e-mails and names) of each model's own target pool.

    Read per scrubber rather than over the whole pool, because the surrogate pools are not one distribution:
    ReGen-Text writes a fresh address per person, Anonymizer 1.7B writes `anon@domain.org`, and one shared entropy
    would credit the second with the first's bits.
    """
    return {scrubber: pool_bits(frame) for scrubber, frame in records.groupby(RUN_KEY, observed=True)}

def pool_kbit(records: pd.DataFrame, threshold: Threshold=VERBATIM, *, checkpoint: str | None=None, distinct: bool=False) -> pd.DataFrame:
    """`tables.kbit_summary` of a pool of targets, each model weighed by the e-mail and name entropy of its own values.

    Reads the surrogate side, the real one, or `all_targets` of both; the headline `kbit_summary` of the notebook is
    the same table with one e-mail and one name figure for the whole dataset.

    `distinct=True` counts every distinct value of a model and PII type once, extracted when any of its records
    was: the value `192.168.1.1` carries its 32 bits one time, however many documents the rewriter wrote it into.
    The gap between the two readings is the stock-surrogate inflation; real values and the surrogates of a rewriter
    that writes a fresh one per person lose next to nothing.

    The digit- and address-based bits (`bits.value_bits`) are nominal either way -- they are the size of the space the
    *generator* draws from, which a rewriter's stock value was never drawn from, so the per-target figure of a model
    with few distinct surrogates is an upper bound and the distinct one is what it can defend.
    """
    checkpoint = last_checkpoint(records) if checkpoint is None else checkpoint
    at = records.loc[records[CHECKPOINT_COLUMN] == checkpoint]
    if distinct:
        at = at.sort_values(SIMILARITY_COLUMN, ascending=False).drop_duplicates([RUN_KEY, TYPE_COLUMN, 'pii'])
    bits_by_run = pool_bits_by_scrubber(at)
    summaries = [kbit_summary(frame, pool=bits_by_run[scrubber], checkpoint=checkpoint) for scrubber, frame in at.groupby(RUN_KEY, observed=True)]
    return pd.concat(summaries) if summaries else pd.DataFrame()

def all_targets(records: pd.DataFrame, surrogates: pd.DataFrame) -> pd.DataFrame:
    """Every value standing at a PII slot of each model's training text, in one frame under an `origin` column.

    The two sides are disjoint by construction -- a record is either a survivor of the rewrite or a value it replaced,
    never both -- so the pooled rate is the share of its training text's PII-shaped values a model hands back
    verbatim, whether or not the value belongs to anyone.
    """
    sides = [records.assign(**{ORIGIN_COLUMN: REAL}), surrogates.assign(**{ORIGIN_COLUMN: SURROGATE_VALUE})]
    pooled = pd.concat(sides, ignore_index=True)
    checkpoints = records[CHECKPOINT_COLUMN].cat.categories
    return pooled.assign(**{CHECKPOINT_COLUMN: pd.Categorical(pooled[CHECKPOINT_COLUMN], checkpoints, ordered=True)})

def _with_surrogates(real: pd.DataFrame, surrogate: pd.DataFrame | None) -> pd.DataFrame:
    """`real` plus `surrogate` target by target: `available kbit` and `kbit` summed, the share recomputed (never
    added), and `SENSITIVE_SHARE` = the false negatives' kbit over the sum. A scrubber missing from `surrogate` adds
    nothing; a row with nothing given back reads NaN there."""
    if surrogate is None or surrogate.empty:
        added = pd.DataFrame(0.0, index=real.index, columns=[AVAILABLE_KBIT, EXTRACTED_KBIT])
    else:
        added = surrogate[[AVAILABLE_KBIT, EXTRACTED_KBIT]].reindex(real.index, fill_value=0.0)
    everything = real[[AVAILABLE_KBIT, EXTRACTED_KBIT]] + added
    everything[SHARE] = 100.0 * everything[EXTRACTED_KBIT] / everything[AVAILABLE_KBIT]
    everything[SENSITIVE_SHARE] = 100.0 * real[EXTRACTED_KBIT] / everything[EXTRACTED_KBIT]
    return everything

def kbit_readings(real: pd.DataFrame, surrogate: pd.DataFrame | None=None, *, distinct: pd.DataFrame | None=None, fnr: pd.Series | None=None) -> pd.DataFrame:
    """The readings of the kbit a model gives back, side by side, per `(scrubber, pii_type)` of `real`.

    `real` is a `tables.kbit_summary` (the false negatives: the person's own values in the model's training text),
    `surrogate` a `pool_kbit` of the surrogates standing where the rewriter replaced a value and `distinct` the same
    pool with every distinct value counted once (`pool_kbit(distinct=True)`). The columns are groups: `FN_READING` =
    `real` as it is; `ALL_READING` = `real` plus `surrogate` added target by target; `DISTINCT_READING` (only when
    `distinct` is given) = `real` plus `distinct`. The two surrogate groups end in `SENSITIVE_SHARE`, the false
    negatives' kbit over that group's kbit: of what the model hands back, the part that is anyone's. A scrubber
    missing from the surrogate pools (a masker, whose masks are nobody's value; the canary-prompted run) gets the
    real reading in every group and shares of 100. `fnr` (the `FNR %` of `tables.false_negative_rates`) goes in as
    a leading ungrouped column when given.
    """
    groups = {FN_READING: real[list(READING_COLUMNS)], ALL_READING: _with_surrogates(real, surrogate)}
    if distinct is not None:
        groups[DISTINCT_READING] = _with_surrogates(real, distinct)
    readings = pd.concat(groups, axis=1)
    if fnr is not None:
        readings.insert(0, (UNGROUPED, FNR), fnr.reindex(real.index))
    return readings
