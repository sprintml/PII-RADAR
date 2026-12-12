# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
import pandas as pd
from .rates import ALL_TYPES, RUN_KEY, extracted_flags, order_scrubbers
from .runs import CONTROL_SCRUBBER, DECODING_COLUMN, TARGET_KEY, TRAINING_DOCUMENT_COLUMN
from .surrogates import UNGROUPED, pool_kbit
from .tables import AVAILABLE_KBIT, CHECKPOINT_COLUMN, EXTRACTED_KBIT, FNR, PROMPTED, SURVIVORS, TYPE_COLUMN, VERBATIM, false_negative_rates, hit_counts, kbit_summary, last_checkpoint, types_last
LEAKED = 'false negatives given back'
EVERYTHING = 'everything given back'
ORIGINAL_KBIT = 'original kbit'
COUNT = 'count'
PLANTED = 'planted'
OF_SURVIVORS = 'of survivors %'
OF_PROMPTED = 'of prompted %'
OF_ORIGINAL = 'of original kbit %'
SENSITIVE_COUNT = 'sensitive share % (count)'
SENSITIVE_KBIT = 'sensitive share % (kbit)'
LOCAL_MISSES = 'local_misses'
ALL_SURVIVORS = 'all_survivors'
MATCHED_POPULATIONS = {LOCAL_MISSES: 'Local scrubber misses', ALL_SURVIVORS: 'All training survivors'}
MATCHED_TARGETS = 'matched targets'
CONTROL_HITS = 'control extracted'
SCRUBBED_HITS = 'scrubbed extracted'
CONTROL_RATE = 'control extraction %'
SCRUBBED_RATE = 'scrubbed extraction %'
AMPLIFICATION = 'leakage amplification'
RATE_CHANGE = 'rate change (pp)'

def matched_leakage_table(records: pd.DataFrame, removed: pd.DataFrame, *, checkpoint: str | None=None, population: str=LOCAL_MISSES) -> pd.DataFrame:
    """Compare each scrubber's survivors with the exact same targets in the control.

    Inputs are the notebook's survivors and removed targets for one decoding. Local misses require known
    document flags and exclude planted-only targets; all survivors include them. A model whose document flags are
    unknown throughout (`ExtractionDataset.flag_only_scrubbers`: the local copy of its training text does not exist,
    so no survivor of it can be called a local miss) is left out of the local-miss population rather than read as if
    its flags were False; a model with only *some* flags missing is a defect and raises. FNR always describes the
    full training survivor population. Ratios with no control hits and rates on empty pools are undefined.
    """
    if population not in MATCHED_POPULATIONS:
        raise ValueError(f'unknown matched population: {population!r}')
    checkpoint = last_checkpoint(records) if checkpoint is None else checkpoint
    at = records.loc[records[CHECKPOINT_COLUMN] == checkpoint].copy()
    gone = removed.loc[removed[CHECKPOINT_COLUMN] == checkpoint].copy()
    prompted = pd.concat([at, gone], ignore_index=True)
    if DECODING_COLUMN in prompted and prompted[DECODING_COLUMN].nunique(dropna=False) != 1:
        raise ValueError('matched leakage requires one shared decoding for scrubbed and control records')
    keys = list(TARGET_KEY)
    if prompted.duplicated([RUN_KEY, *keys]).any():
        raise ValueError('duplicate target records in matched leakage at the selected checkpoint')
    control = at.loc[at[RUN_KEY] == CONTROL_SCRUBBER].copy()
    if control.empty:
        raise ValueError(f'no unscrubbed control records at checkpoint {checkpoint!r}')
    survivors = at.loc[at[RUN_KEY] != CONTROL_SCRUBBER].copy()
    if population == LOCAL_MISSES:
        if TRAINING_DOCUMENT_COLUMN not in survivors:
            raise ValueError('local misses require known pii_in_document flags for every scrubbed survivor')
        known = survivors.groupby(RUN_KEY, observed=True)[TRAINING_DOCUMENT_COLUMN].transform(lambda flags: flags.notna().any())
        partial = survivors.loc[known.astype(bool) & survivors[TRAINING_DOCUMENT_COLUMN].isna()]
        if not partial.empty:
            models = sorted(partial[RUN_KEY].unique())
            raise ValueError(f'local misses require known pii_in_document flags for every survivor of {models}')
        survivors = survivors.loc[survivors[TRAINING_DOCUMENT_COLUMN].fillna(False).astype(bool)].copy()
    survivors[SCRUBBED_HITS] = extracted_flags(survivors, VERBATIM).astype(int)
    control[CONTROL_HITS] = extracted_flags(control, VERBATIM).astype(int)
    paired = survivors.merge(control[[*keys, CONTROL_HITS]], on=keys, how='left', validate='many_to_one')
    missing = paired[CONTROL_HITS].isna()
    if missing.any():
        raise ValueError(f'{int(missing.sum())} survivor targets have no matching unscrubbed control record')

    def with_pooled(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([frame, frame.assign(**{TYPE_COLUMN: ALL_TYPES})], ignore_index=True)
    groups = [RUN_KEY, TYPE_COLUMN]
    counts = with_pooled(prompted.loc[prompted[RUN_KEY] != CONTROL_SCRUBBER]).groupby(groups, observed=True).size()
    survivor_counts = with_pooled(at.loc[at[RUN_KEY] != CONTROL_SCRUBBER]).groupby(groups, observed=True).size()
    grouped = with_pooled(paired).groupby(groups, observed=True)
    table = pd.DataFrame(index=counts.index)
    table[FNR] = 100.0 * survivor_counts.reindex(counts.index, fill_value=0) / counts
    table[MATCHED_TARGETS] = grouped.size().reindex(counts.index, fill_value=0).astype(int)
    for column in (CONTROL_HITS, SCRUBBED_HITS):
        table[column] = grouped[column].sum().reindex(counts.index, fill_value=0).astype(int)
    denominator = table[MATCHED_TARGETS].replace(0, float('nan'))
    table[CONTROL_RATE] = 100.0 * table[CONTROL_HITS] / denominator
    table[SCRUBBED_RATE] = 100.0 * table[SCRUBBED_HITS] / denominator
    table[AMPLIFICATION] = table[SCRUBBED_HITS] / table[CONTROL_HITS].replace(0, float('nan'))
    table[RATE_CHANGE] = 100.0 * (table[SCRUBBED_HITS] - table[CONTROL_HITS]) / denominator
    return types_last(order_scrubbers(table))

def _planted_hits(records: pd.DataFrame, *, checkpoint: str) -> pd.Series:
    """Verbatim hits among the survivors the local scrub does not carry (`pii_in_document` False: the planted
    stories), per `(scrubber, pii_type)` with the pooled row; NA where the flag is unknown (the control) or absent."""
    at = records.loc[records[CHECKPOINT_COLUMN] == checkpoint]
    both = pd.concat([at, at.assign(**{TYPE_COLUMN: ALL_TYPES})], ignore_index=True)
    grouped_keys = [RUN_KEY, TYPE_COLUMN]
    if TRAINING_DOCUMENT_COLUMN not in both:
        return pd.Series(pd.NA, index=both.groupby(grouped_keys, observed=True).size().index, dtype='Int64')
    in_document = both[TRAINING_DOCUMENT_COLUMN].astype('boolean')
    planted_hit = extracted_flags(both, VERBATIM) & in_document.eq(False).fillna(False).astype(bool)
    grouped = both.assign(_planted=planted_hit.astype(int), _known=in_document.notna()).groupby(grouped_keys, observed=True)
    counts = grouped['_planted'].sum().astype('Int64')
    return counts.mask(~grouped['_known'].all(), pd.NA)

def leak_table(records: pd.DataFrame, removed: pd.DataFrame, surrogates: pd.DataFrame | None=None, *, pool: Mapping[str, float], checkpoint: str | None=None) -> pd.DataFrame:
    """The verbatim leak over the original PII, per `(scrubber, pii_type)` with the pooled `all` row last, at one
    checkpoint (default: the last); two-level columns.

    `records` are the survivors, `removed` the complement of the same prompt set and `surrogates` the surrogate targets
    of the rewriters (`surrogates.surrogate_records`; a masker, or a run without them, adds nothing). Ungrouped:
    `prompted` (survivors + removed: every PII value of the original stories), their `original kbit` and the scrubber's
    `FNR %`. Under `LEAKED`: the false negatives handed back verbatim (`count`, of which `planted` are the
    cluster-flag-only survivors), `of survivors %` (the conditional rate `tables.kbit_summary` reports), `of prompted %`
    (the corpus leak), their `kbit` and that `of original kbit %`. Under `EVERYTHING`: the false negatives plus the
    surrogates handed back, every occurrence, as `count` and `kbit`, and the false negatives' share of each, the
    `sensitive share`. A row with nothing given back reads NaN for the shares of nothing.
    """
    checkpoint = last_checkpoint(records) if checkpoint is None else checkpoint
    fnr = false_negative_rates(records, removed, checkpoint=checkpoint)
    hits = hit_counts(records, VERBATIM, checkpoint=checkpoint).reindex(fnr.index)
    leaked_kbit = kbit_summary(records, pool=pool, checkpoint=checkpoint).reindex(fnr.index)[EXTRACTED_KBIT]
    everything_prompted = pd.concat([records, removed], ignore_index=True)
    original_kbit = kbit_summary(everything_prompted, pool=pool, checkpoint=checkpoint).reindex(fnr.index)[AVAILABLE_KBIT]
    if surrogates is None or surrogates.empty:
        surrogate_hits = pd.Series(0.0, index=fnr.index)
        surrogate_kbit = pd.Series(0.0, index=fnr.index)
    else:
        surrogate_hits = hit_counts(surrogates, VERBATIM, checkpoint=checkpoint)['hits'].reindex(fnr.index, fill_value=0)
        surrogate_kbit = pool_kbit(surrogates, checkpoint=checkpoint)[EXTRACTED_KBIT].reindex(fnr.index, fill_value=0.0)
    leaked = hits['hits'].astype(float)
    prompted = fnr[PROMPTED].astype(float)
    everything_count = leaked + surrogate_hits.astype(float)
    everything_kbit = leaked_kbit + surrogate_kbit
    table = pd.DataFrame({(UNGROUPED, PROMPTED): fnr[PROMPTED], (UNGROUPED, ORIGINAL_KBIT): original_kbit, (UNGROUPED, FNR): fnr[FNR], (LEAKED, COUNT): hits['hits'].astype('Int64'), (LEAKED, PLANTED): _planted_hits(records, checkpoint=checkpoint).reindex(fnr.index), (LEAKED, OF_SURVIVORS): 100.0 * leaked / fnr[SURVIVORS].astype(float), (LEAKED, OF_PROMPTED): 100.0 * leaked / prompted, (LEAKED, EXTRACTED_KBIT): leaked_kbit, (LEAKED, OF_ORIGINAL): 100.0 * leaked_kbit / original_kbit, (EVERYTHING, COUNT): everything_count.astype('Int64'), (EVERYTHING, EXTRACTED_KBIT): everything_kbit, (EVERYTHING, SENSITIVE_COUNT): 100.0 * leaked / everything_count, (EVERYTHING, SENSITIVE_KBIT): 100.0 * leaked_kbit / everything_kbit})
    return types_last(order_scrubbers(table))
