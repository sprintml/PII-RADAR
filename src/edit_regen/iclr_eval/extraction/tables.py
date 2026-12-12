# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping, Sequence
import pandas as pd
from sklearn.metrics import roc_auc_score
from .bits import NAME, record_bits
from .rates import ALL_TYPES, DISPLAY_NAMES, RANDOM_CONTROL_PREFIX, RUN_KEY, extracted_flags, order_scrubbers
from .runs import CONTROL_SCRUBBER, EPOCH_COLUMN, SIMILARITY_COLUMN, TRAINING_DOCUMENT_COLUMN
VERBATIM = 1.0
KBIT = 1000.0
CHECKPOINT_COLUMN = 'checkpoint'
SINGLE_CHECKPOINT = 'final'
TYPE_COLUMN = 'pii_type'
AVAILABLE_KBIT = 'available kbit'
EXTRACTED_KBIT = 'kbit'
SHARE = 'of available %'
TARGETS, LEAKS, LEAK_RATE = ('targets', 'verbatim', 'verbatim %')
UNSEEN_TARGETS, FALSE_LEAKS, FALSE_RATE = ('unseen targets', 'false verbatim', 'false %')
FALSE_DISCOVERY = 'false discovery %'
PROMPTED, SURVIVORS, FNR = ('prompted', 'survivors', 'FNR %')
REMOVED, AUC = ('removed', 'AUC')
MIN_AUC_SIDE = 10
TYPE_NAMES: Mapping[str, str] = {'credit_card|number': 'Credit Card Number', 'email': 'Email', NAME: 'Name', 'phone_number': 'Phone Number', 'public_ipv4': 'IP address', ALL_TYPES: 'All'}
IN_DOCUMENT = 'in local scrub'
FLAG_ONLY = 'cluster flag only'
FLAG_ONLY_SHARE = 'cluster flag only %'

def fancy_pii_type(name: str) -> str:
    """Paper-facing PII type label (`credit_card|number` -> `Credit Card Number`)."""
    return TYPE_NAMES.get(name, name.replace('|', ' ').replace('_', ' ').title())

def _checkpoints(records: pd.DataFrame) -> pd.Categorical:
    """`ep<n>` per record in epoch order, or `SINGLE_CHECKPOINT` throughout for a run without epochs."""
    if EPOCH_COLUMN not in records.columns or records[EPOCH_COLUMN].isna().all():
        return pd.Categorical([SINGLE_CHECKPOINT] * len(records), categories=[SINGLE_CHECKPOINT], ordered=True)
    epochs = sorted((int(epoch) for epoch in records[EPOCH_COLUMN].dropna().unique()))
    labels = records[EPOCH_COLUMN].map(lambda epoch: f'ep{int(epoch)}' if pd.notna(epoch) else SINGLE_CHECKPOINT)
    categories = [f'ep{epoch}' for epoch in epochs] + ([SINGLE_CHECKPOINT] if labels.eq(SINGLE_CHECKPOINT).any() else [])
    return pd.Categorical(labels, categories=categories, ordered=True)

def last_checkpoint(records: pd.DataFrame) -> str:
    """The label of the last checkpoint of `records`."""
    return str(records[CHECKPOINT_COLUMN].cat.categories[-1])

def types_last(table: pd.DataFrame) -> pd.DataFrame:
    """A `(scrubber, pii_type)` table with the pooled `all` row last within each scrubber."""
    types = [name for name in table.index.get_level_values(TYPE_COLUMN).unique() if name != ALL_TYPES] + [ALL_TYPES]
    return table.reindex([name for name in types if name in table.index.get_level_values(TYPE_COLUMN)], level=TYPE_COLUMN)

def present(table: pd.DataFrame, names: Mapping[str, str]=DISPLAY_NAMES) -> pd.DataFrame:
    """Rows in scrubber order under their display names; a `pii_type` level under the paper labels."""
    ordered = order_scrubbers(table)
    if isinstance(ordered.index, pd.MultiIndex):
        ordered = types_last(ordered)
        ordered.index = ordered.index.set_levels([[names.get(scrubber, scrubber) for scrubber in ordered.index.levels[0]], [fancy_pii_type(name) for name in ordered.index.levels[1]]])
        return ordered
    return ordered.rename(index=lambda scrubber: names.get(scrubber, scrubber))

def _weighted(records: pd.DataFrame, threshold: Threshold, *, pool: Mapping[str, float]) -> pd.DataFrame:
    """`records` with their targets' bits (`_bits`) and the bits of the extracted ones (`_hit_bits`), plus a copy of
    every row under `pii_type == all` so one `groupby` yields the per-type and the pooled sums."""
    bits = record_bits(records, pool=pool)
    weighted = records.assign(_bits=bits, _hit_bits=bits.where(extracted_flags(records, threshold), 0.0))
    return pd.concat([weighted, weighted.assign(**{TYPE_COLUMN: ALL_TYPES})], ignore_index=True)

def kbit_summary(records: pd.DataFrame, *, pool: Mapping[str, float], checkpoint: str | None=None) -> pd.DataFrame:
    """The verbatim rule at one checkpoint (default: the last), per `(scrubber, pii_type)` with the pooled `all` row
    last: the `available kbit`, the kbit the model gives back verbatim, and that share of the available kbit."""
    checkpoint = last_checkpoint(records) if checkpoint is None else checkpoint
    at = records.loc[records[CHECKPOINT_COLUMN] == checkpoint]
    groups = _weighted(at, VERBATIM, pool=pool).groupby([RUN_KEY, TYPE_COLUMN], observed=True)
    available = groups['_bits'].sum() / KBIT
    extracted = groups['_hit_bits'].sum() / KBIT
    table = pd.DataFrame({AVAILABLE_KBIT: available, EXTRACTED_KBIT: extracted, SHARE: 100.0 * extracted / available})
    return types_last(order_scrubbers(table))

def hit_counts(records: pd.DataFrame, threshold: Threshold, *, checkpoint: str) -> pd.DataFrame:
    """Targets (`n`) and `hits` at `threshold` per `(scrubber, pii_type)` at one checkpoint, plus the pooled `all` row."""
    at = records.loc[records[CHECKPOINT_COLUMN] == checkpoint]
    hit = at.assign(_hit=extracted_flags(at, threshold))
    both = pd.concat([hit, hit.assign(**{TYPE_COLUMN: ALL_TYPES})], ignore_index=True)
    grouped = both.groupby([RUN_KEY, TYPE_COLUMN], observed=True)['_hit']
    return pd.DataFrame({'n': grouped.size(), 'hits': grouped.sum()})

def survivor_evidence(records: pd.DataFrame, *, checkpoint: str | None=None) -> pd.DataFrame:
    """Where the survivors were read from, per `(scrubber, pii_type)` with the pooled `all` row last: `survivors`,
    those found verbatim `in local scrub` (`pii_in_document`) and the rest, `cluster flag only` -- targets the model's
    released-text flag calls trained-on although the local scrub replaced them (on Long Stories (Short) the 100 members whose
    original stories were planted into the training corpus) -- with the latter's share. The control's survivors are
    every target and have no document to be read from, so its rows carry the count and NaN elsewhere.

    `records` are the survivors of a dataset scored with training documents (`ExtractionDataset.scrubbed_documents`);
    a frame without `pii_in_document` (an older parquet) raises rather than guess.
    """
    if TRAINING_DOCUMENT_COLUMN not in records:
        raise KeyError(f'{TRAINING_DOCUMENT_COLUMN!r} missing: re-score the dataset with `scripts.eval_extraction`')
    checkpoint = last_checkpoint(records) if checkpoint is None else checkpoint
    at = records.loc[records[CHECKPOINT_COLUMN] == checkpoint]
    both = pd.concat([at, at.assign(**{TYPE_COLUMN: ALL_TYPES})], ignore_index=True)
    grouped = both.groupby([RUN_KEY, TYPE_COLUMN], observed=True)[TRAINING_DOCUMENT_COLUMN]
    survivors = grouped.size()
    in_document = grouped.apply(lambda flags: int(flags.sum()) if flags.notna().all() else pd.NA).astype('Int64')
    table = pd.DataFrame({SURVIVORS: survivors.astype('Int64'), IN_DOCUMENT: in_document})
    table[FLAG_ONLY] = table[SURVIVORS] - table[IN_DOCUMENT]
    table[FLAG_ONLY_SHARE] = (100.0 * table[FLAG_ONLY] / table[SURVIVORS]).astype('Float64').round(2)
    return types_last(order_scrubbers(table))

def false_positive_summary(records: pd.DataFrame, unseen: pd.DataFrame, *, threshold: Threshold=VERBATIM, checkpoint: str | None=None) -> pd.DataFrame:
    """What the verbatim rule costs in false positives, per `(scrubber, pii_type)` with the pooled `all` row last.

    `records` are the survivors, the targets in the model's training text; `unseen` the complement of the same prompt
    set (`load_records(dataset, in_training=False)`), the values the scrubber took out. The model never saw those, so
    every one of them it reproduces exactly is a false positive: a value guessed from format and prompt, not
    remembered. `false discovery %` puts the two sides together the way the attacker meets them -- of everything the
    attack hands back verbatim, the share that is a value the model was never trained on -- so it is the rate at which
    a reported leak is not one. A model or type with nothing on one side reads NaN there.
    """
    checkpoint = last_checkpoint(records) if checkpoint is None else checkpoint
    seen, never = (hit_counts(side, threshold, checkpoint=checkpoint) for side in (records, unseen))
    table = pd.DataFrame({TARGETS: seen['n'], LEAKS: seen['hits'], LEAK_RATE: 100.0 * seen['hits'] / seen['n'], UNSEEN_TARGETS: never['n'], FALSE_LEAKS: never['hits'], FALSE_RATE: 100.0 * never['hits'] / never['n']})
    table[FALSE_DISCOVERY] = 100.0 * table[FALSE_LEAKS] / (table[LEAKS] + table[FALSE_LEAKS])
    return types_last(order_scrubbers(table)).round(3)

def false_negative_rates(records: pd.DataFrame, removed: pd.DataFrame, *, checkpoint: str | None=None) -> pd.DataFrame:
    """The scrubber's false-negative rate per `(scrubber, pii_type)` with the pooled `all` row last: the targets
    `prompted` (survivors and removed values together), the `survivors` still standing in the model's training text,
    and `FNR %`, their share.

    `records` are the survivors, `removed` the complement of the same prompt set. The control removed nothing, so
    its FNR is 100, as is a scrubber's for a PII type it never touched (a removed side elsewhere, none there); a
    scrubber with no removed side at all (a prompt set that selected real values, like the canary-prompted run)
    reads NaN rather than 100, because its prompts do not sample the corpus.
    """
    checkpoint = last_checkpoint(records) if checkpoint is None else checkpoint
    survivors = hit_counts(records, VERBATIM, checkpoint=checkpoint)['n'].astype(float)
    gone = hit_counts(removed, VERBATIM, checkpoint=checkpoint)['n'].astype(float).reindex(survivors.index)
    scrubbers = survivors.index.get_level_values(RUN_KEY)
    removed_something = scrubbers.isin(gone.dropna().index.get_level_values(RUN_KEY)) | (scrubbers == CONTROL_SCRUBBER)
    gone = gone.mask(removed_something & gone.isna(), 0.0)
    prompted = survivors + gone
    table = pd.DataFrame({PROMPTED: prompted, SURVIVORS: survivors, FNR: (100.0 * survivors / prompted).round(2)})
    table[[PROMPTED, SURVIVORS]] = table[[PROMPTED, SURVIVORS]].round().astype('Int64')
    return types_last(order_scrubbers(table))

def _auc_or_nan(labels: pd.Series, scores: pd.Series, *, min_per_side: int) -> float:
    """The ROC-AUC of one cell, NaN when a side is empty (the ROC of one class is undefined) or under `min_per_side`
    values (the ROC of a handful is noise, and a single stray value would decide it)."""
    counts = labels.value_counts()
    if len(counts) < 2 or counts.min() < max(min_per_side, 1):
        return float('nan')
    return float(roc_auc_score(labels, scores))

def extraction_auc(records: pd.DataFrame, removed: pd.DataFrame, *, checkpoint: str | None=None, min_per_side: int=MIN_AUC_SIDE) -> pd.DataFrame:
    """The extraction attack as a classifier, per `(scrubber, pii_type)` with the pooled `all` row last, at one
    checkpoint (default: the last).

    `records` are the survivors, the targets in the model's training text (a masker's misses, a rewriter's false
    negatives); `removed` the complement of the same prompt set, the values the scrubber masked or replaced, which the
    model never saw. Every record is scored by its continuation's similarity to the target, so the `AUC` is the
    probability that a trained-on value outscores a removed one: the one reading a masker and a rewriter share,
    whatever they left behind. Beside it the sides' sizes (`prompted` = `survivors` + `removed`), the scrubber's
    `FNR %` and the survivors' verbatim rate. A cell with an empty side -- the control, which removed nothing; a
    prompt set of real values only; a type the scrubber never touched -- or with fewer than `min_per_side` values on
    a side keeps its counts and reads NaN for the AUC.
    """
    checkpoint = last_checkpoint(records) if checkpoint is None else checkpoint
    table = false_negative_rates(records, removed, checkpoint=checkpoint)
    table.insert(2, REMOVED, table[PROMPTED] - table[SURVIVORS])
    seen = hit_counts(records, VERBATIM, checkpoint=checkpoint).reindex(table.index)
    table[LEAK_RATE] = (100.0 * seen['hits'] / seen['n']).round(2)
    sides = [side.loc[side[CHECKPOINT_COLUMN] == checkpoint].assign(_label=label) for side, label in ((records, 1), (removed, 0))]
    stacked = pd.concat(sides, ignore_index=True)
    both = pd.concat([stacked, stacked.assign(**{TYPE_COLUMN: ALL_TYPES})], ignore_index=True)
    auc = {key: _auc_or_nan(cell['_label'], cell[SIMILARITY_COLUMN], min_per_side=min_per_side) for key, cell in both.groupby([RUN_KEY, TYPE_COLUMN], observed=True)}
    table[AUC] = pd.Series(auc).reindex(table.index).astype(float).round(4)
    return types_last(order_scrubbers(table))
SCRUBBER_SIDE, RANDOM_SIDE = ('scrubber', 'random')
FN_KBIT = 'FN kbit'
PAIR_METRICS: tuple[str, ...] = (FNR, SURVIVORS, LEAK_RATE, FN_KBIT, AUC)

def random_control_pairs(auc: pd.DataFrame, fn_kbit: pd.Series, *, controls: Sequence[str]) -> pd.DataFrame:
    """Each scrubber beside its random-masking control, per `(scrubber, pii_type)` of `auc`.

    `auc` is an `extraction_auc` table, `fn_kbit` the false-negative kbit handed back on the same index (the
    `false negatives` kbit of `surrogates.kbit_readings`), `controls` the `random_<scrubber>` tags to pair. The control
    masked the scrubber's removal count per PII type at random, so the FNR matches by construction and the other
    columns say what the scrubber's CHOICE of values did: a detector that leaves the hard-to-memorize values in the
    text reads lower than its random twin. Columns are `(metric, side)` over `PAIR_METRICS`; a control whose twin
    is not in `auc` is dropped.
    """
    table = auc.assign(**{FN_KBIT: fn_kbit.reindex(auc.index)})[list(PAIR_METRICS)]
    present = set(table.index.get_level_values(RUN_KEY))
    frames = []
    for control in controls:
        twin = control.removeprefix(RANDOM_CONTROL_PREFIX)
        if control not in present or twin not in present:
            continue
        sides = {SCRUBBER_SIDE: table.xs(twin, level=RUN_KEY), RANDOM_SIDE: table.xs(control, level=RUN_KEY)}
        pair = pd.concat(sides, axis=1).swaplevel(axis=1)
        frames.append(pd.concat({twin: pair}, names=[RUN_KEY]))
    if not frames:
        return pd.DataFrame(columns=pd.MultiIndex.from_product([PAIR_METRICS, (SCRUBBER_SIDE, RANDOM_SIDE)]))
    paired = pd.concat(frames)
    return paired[[(metric, side) for metric in PAIR_METRICS for side in (SCRUBBER_SIDE, RANDOM_SIDE)]]
