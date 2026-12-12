# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
import numpy as np
import pandas as pd
from ..blind_mia.attack import METRIC_NAMES
from ..blind_mia.regex_ladder import ADVANTAGE, AUC_SE, CELL_METRIC_NAMES, GOLD_PASS, LOOSE, POINT_COLUMNS, RULE_AUC, RULE_AUC_SE, RULE_METRIC_NAMES, RUNGS, SHAPE, STRICT, SURROGATE_PASS, cell_metrics, ladder_score, rung_column
from .bits import VALUE_COLUMN
from .rates import ALL_TYPES, RUN_KEY, extracted_flags, order_scrubbers
from .surrogates import DISTINCT_SURROGATES, ORIGIN_COLUMN, REAL, SURROGATE_VALUE, all_targets
from .tables import CHECKPOINT_COLUMN, TYPE_COLUMN, VERBATIM, last_checkpoint, types_last
IP_TYPE = 'public_ipv4'
IPV4_KIND, IPV6_KIND = ('IPV4', 'IPV6')
KIND_BY_TYPE: Mapping[str, str] = MappingProxyType({'credit_card|number': 'CREDIT_CARD', 'email': 'EMAIL', 'name': 'PERSON_NAME', 'phone_number': 'PHONE', IP_TYPE: IPV4_KIND})

def kind_of(pii_type: str, value: object) -> str | None:
    """The ladder kind of one value: `KIND_BY_TYPE` of its type, except that an IP written with colons is IPv6."""
    kind = KIND_BY_TYPE.get(pii_type)
    if kind == IPV4_KIND and ':' in str(value):
        return IPV6_KIND
    return kind
SCORE_COLUMN = 'rungs passed'
REAL_N, SURROGATE_N = ('n real', 'n surrogate')
REAL_PASS = 'real_pass'
MIN_PER_SIDE = 10
SHOWN_RUNGS = (LOOSE, SHAPE, STRICT)
AUC, TPR_AT_5 = ('auc', 'tpr@5%fpr')
AUC_MACRO = 'auc_macro'
N_TYPES = 'n types'
CI_Z = 1.96
REAL_LABEL, SURROGATE_LABEL, ADVANTAGE_LABEL = ('real', 'surrogate', 'advantage')
AUC_LABEL, TPR_LABEL = ('AUC', 'TPR@5%FPR')
AUC_CI_LABEL, AUC_MACRO_LABEL, TYPES_LABEL = ('AUC 95% +/-', 'AUC macro', 'types')
DEPTH_GROUP = 'AUC of the ladder cut at rung'
RUNG_GROUP = 'AUC of the rung on its own'
UNGROUPED = ''
SIDE_COLUMNS = (RUN_KEY, TYPE_COLUMN, 'user_id', VALUE_COLUMN, ORIGIN_COLUMN)
POINT_METRICS = tuple((rung_column(rung, column) for rung in RUNGS for column in POINT_COLUMNS))
RULE_METRICS = tuple((rung_column(rung, metric) for rung in RUNGS for metric in RULE_METRIC_NAMES))
DEPTH_METRICS = tuple((rung_column(rung, metric) for rung in RUNGS for metric in CELL_METRIC_NAMES))
METRIC_COLUMNS = (*CELL_METRIC_NAMES, *POINT_METRICS, *RULE_METRICS, *DEPTH_METRICS)
COUNT_COLUMNS = (REAL_N, SURROGATE_N, DISTINCT_SURROGATES)
TPR_NAMES = tuple((name for name in METRIC_NAMES if name != AUC))
PAIR_WEIGHTED = (AUC, *(rung_column(rung, name) for rung in RUNGS for name in (AUC, RULE_AUC)))
QUADRATURE = (AUC_SE, *(rung_column(rung, name) for rung in RUNGS for name in (AUC_SE, RULE_AUC_SE)))
REAL_WEIGHTED = (*TPR_NAMES, *(rung_column(rung, name) for rung in RUNGS for name in (*TPR_NAMES, REAL_PASS)))
SURROGATE_WEIGHTED = tuple((rung_column(rung, SURROGATE_PASS) for rung in RUNGS))

def extracted_sides(records: pd.DataFrame, surrogates: pd.DataFrame, *, checkpoint: str | None=None) -> pd.DataFrame:
    """The values handed back verbatim at one checkpoint (default: the last), real and surrogate side together.

    One row per extracted target of `surrogates.all_targets(records, surrogates)`: `scrubber`, `pii_type`,
    `user_id`, the value (`pii`, the raw string -- the rungs read its separators) and its `origin` (`real` or
    `surrogate`).
    """
    pooled = all_targets(records, surrogates)
    checkpoint = last_checkpoint(pooled) if checkpoint is None else checkpoint
    at = pooled.loc[pooled[CHECKPOINT_COLUMN] == checkpoint]
    return at.loc[extracted_flags(at, VERBATIM), list(SIDE_COLUMNS)].reset_index(drop=True)

def score_sides(sides: pd.DataFrame) -> pd.DataFrame:
    """`sides` with `rungs passed`: the ladder score of every value for its PII type's kind."""
    kinds = pd.Series([kind_of(pii_type, value) for pii_type, value in zip(sides[TYPE_COLUMN], sides[VALUE_COLUMN], strict=True)], index=sides.index, dtype=object)
    unknown = sorted(set(sides.loc[kinds.isna(), TYPE_COLUMN]))
    if unknown:
        raise KeyError(f'no ladder kind for PII types {unknown}: extend `KIND_BY_TYPE`')
    scores = [ladder_score(value, kind) for value, kind in zip(sides[VALUE_COLUMN], kinds, strict=True)]
    return sides.assign(**{SCORE_COLUMN: scores})

def _cell(cell: pd.DataFrame, *, min_per_side: int) -> dict[str, float]:
    """Counts of one `(scrubber, pii_type)` cell, plus `regex_ladder.cell_metrics` when both sides are large enough."""
    is_surrogate = cell[ORIGIN_COLUMN] == SURROGATE_VALUE
    real = cell.loc[cell[ORIGIN_COLUMN] == REAL, SCORE_COLUMN]
    fake = cell.loc[is_surrogate, SCORE_COLUMN]
    scored = min(len(real), len(fake)) >= max(min_per_side, 1)
    row: dict[str, float] = {REAL_N: len(real), SURROGATE_N: len(fake), DISTINCT_SURROGATES: cell.loc[is_surrogate, VALUE_COLUMN].nunique(), N_TYPES: int(scored)}
    if scored:
        metrics = cell_metrics(real.tolist(), fake.tolist())
        row.update({rung_column(rung, REAL_PASS): metrics.pop(rung_column(rung, GOLD_PASS)) for rung in RUNGS})
        row.update(metrics)
    return row

def _within_type_row(row_by_type: Mapping[str, Mapping[str, float]], cell: pd.DataFrame) -> dict[str, float]:
    """One scrubber's pooled row: its per-type readings combined without ever pairing two types.

    The row used to be a second ROC over every type at once, which scored cross-type pairs -- a real name against a
    surrogate IP address, a comparison no attacker makes, the slot's kind being the one thing the attacker always
    knows -- and weighted the types by whatever the model happened to emit, so a rewriter that wrote more of the
    hard kind read as the better-covered one. Here every pair stays inside its type. `AUC` is the stratified
    U-statistic, each type weighted by the pairs it contributes: the same estimator with the cross-type pairs
    dropped, and the reading for this haul. `AUC_MACRO` gives every type the same say, so two scrubbers can be
    compared without their emission mix deciding it. A TPR and a real pass rate are averaged over the real side, a
    surrogate pass rate over the surrogate side, an advantage is the difference of the two pooled rates, and the
    standard errors add in quadrature over strata that share no value.

    A type too thin to score drops out of the row entirely, its counts included, so every figure describes the one
    population the AUC is over; `N_TYPES` says how many types are left.
    """
    scored = {pii_type: row for pii_type, row in row_by_type.items() if not pd.isna(row.get(AUC, float('nan')))}
    kept = cell.loc[cell[TYPE_COLUMN].isin(scored)]
    is_surrogate = kept[ORIGIN_COLUMN] == SURROGATE_VALUE
    pooled: dict[str, float] = {REAL_N: int((kept[ORIGIN_COLUMN] == REAL).sum()), SURROGATE_N: int(is_surrogate.sum()), DISTINCT_SURROGATES: kept.loc[is_surrogate, VALUE_COLUMN].nunique(), N_TYPES: len(scored)}
    if not scored:
        return pooled
    rows = list(scored.values())
    reals = np.array([row[REAL_N] for row in rows], dtype=float)
    fakes = np.array([row[SURROGATE_N] for row in rows], dtype=float)
    pairs = reals * fakes
    weights_by_column = {**dict.fromkeys(PAIR_WEIGHTED, pairs), **dict.fromkeys(REAL_WEIGHTED, reals), **dict.fromkeys(SURROGATE_WEIGHTED, fakes)}
    for column, weights in weights_by_column.items():
        pooled[column] = float(np.average([row[column] for row in rows], weights=weights))
    shares = pairs / pairs.sum()
    for column in QUADRATURE:
        pooled[column] = float(np.sqrt(np.sum((shares * np.array([row[column] for row in rows])) ** 2)))
    pooled[AUC_MACRO] = float(np.mean([row[AUC] for row in rows]))
    for rung in RUNGS:
        pooled[rung_column(rung, ADVANTAGE)] = pooled[rung_column(rung, REAL_PASS)] - pooled[rung_column(rung, SURROGATE_PASS)]
    return pooled

def ladder_table(sides: pd.DataFrame, *, min_per_side: int=MIN_PER_SIDE) -> pd.DataFrame:
    """The ladder attack per `(scrubber, pii_type)` with the pooled `all` row last.

    Members are the real values a model handed back, non-members the surrogates it handed back. Every AUC is a
    within-type one: a per-type row scores that type's two pools, and the pooled row combines those readings
    (`_within_type_row`) rather than running a second ROC over the types at once, so no real value is ever ranked
    against a surrogate of another kind.

    Columns: `n real`, `n surrogate`, `distinct surrogates`, `n types` (the types the row's metrics cover), then the
    `regex_ladder.cell_metrics` of the cell -- `auc` with its standard error `auc_se` and the TPRs of the whole
    ladder, per rung the real pass rate (`<rung>_real_pass`), the surrogate pass rate and their difference
    (`advantage`), and per rung the metrics of the ladder cut there (`<rung>_auc`, ...) -- and on the pooled row
    `auc_macro`. A cell with a side under `min_per_side` keeps its counts and reads NaN elsewhere, and drops out of
    its scrubber's pooled row.
    """
    scored = score_sides(sides)
    rows = {key: _cell(cell, min_per_side=min_per_side) for key, cell in scored.groupby([RUN_KEY, TYPE_COLUMN], observed=True, sort=False)}
    for scrubber, cell in scored.groupby(RUN_KEY, observed=True, sort=False):
        row_by_type = {pii_type: row for (owner, pii_type), row in rows.items() if owner == scrubber}
        rows[scrubber, ALL_TYPES] = _within_type_row(row_by_type, cell)
    metric_columns = [column.replace(GOLD_PASS, REAL_PASS) for column in METRIC_COLUMNS]
    columns = [*COUNT_COLUMNS, N_TYPES, *metric_columns, AUC_MACRO]
    table = pd.DataFrame.from_dict(rows, orient='index', columns=columns)
    table.index = pd.MultiIndex.from_tuples(table.index, names=[RUN_KEY, TYPE_COLUMN])
    table[[*COUNT_COLUMNS, N_TYPES]] = table[[*COUNT_COLUMNS, N_TYPES]].astype(int)
    return types_last(order_scrubbers(table))

def ladder_view(table: pd.DataFrame) -> pd.DataFrame:
    """`ladder_table` for the notebook: the counts, per shown rung the real / surrogate pass rates and the advantage,
    and the whole ladder's AUC and TPR@5%FPR, under two-level column headers."""
    columns: dict[tuple[str, str], pd.Series] = {(UNGROUPED, column): table[column] for column in COUNT_COLUMNS}
    for rung in SHOWN_RUNGS:
        columns[rung, REAL_LABEL] = table[rung_column(rung, REAL_PASS)]
        columns[rung, SURROGATE_LABEL] = table[rung_column(rung, SURROGATE_PASS)]
        columns[rung, ADVANTAGE_LABEL] = table[rung_column(rung, ADVANTAGE)]
    columns[UNGROUPED, AUC_LABEL] = table[AUC]
    columns[UNGROUPED, AUC_CI_LABEL] = CI_Z * table[AUC_SE]
    columns[UNGROUPED, TPR_LABEL] = table[TPR_AT_5]
    return pd.DataFrame(columns)

def pooled_auc_view(table: pd.DataFrame) -> pd.DataFrame:
    """The pooled rows alone, one per scrubber: the two within-type AUCs, the interval, and what they cover.

    The stratified `AUC` weights a type by the pairs it contributes, so it reads as the attack on the haul this
    model produced; `AUC macro` gives every type the same say, so the column ranks models rather than their
    emission mixes. The counts and `types` are the population both are over -- a type too thin to score is in
    neither.
    """
    pooled = table.loc[table.index.get_level_values(TYPE_COLUMN) == ALL_TYPES].droplevel(TYPE_COLUMN)
    return pd.DataFrame({AUC_LABEL: pooled[AUC], AUC_CI_LABEL: CI_Z * pooled[AUC_SE], AUC_MACRO_LABEL: pooled[AUC_MACRO], REAL_N: pooled[REAL_N], SURROGATE_N: pooled[SURROGATE_N], TYPES_LABEL: pooled[N_TYPES]})

def depth_view(table: pd.DataFrame) -> pd.DataFrame:
    """The AUC of the adversary that stops at each shown rung (score = min(rungs passed, k)), one column per rung."""
    return pd.DataFrame({(DEPTH_GROUP, rung): table[rung_column(rung, AUC)] for rung in SHOWN_RUNGS})

def rung_view(table: pd.DataFrame) -> pd.DataFrame:
    """The AUC of each shown rung read alone, as the 0/1 rule "fails this rung means surrogate".

    `depth_view` scores `min(rungs passed, k)`, so its column for a rung still carries every rung below it; this one
    asks what the single regex is worth. On a per-type row it is `0.5 + advantage / 2` and says nothing the advantage
    columns do not -- the pooled row is the reason it exists, where the rules are averaged by the pairs each type
    contributes rather than by the two sides separately, and so is comparable with the pooled `AUC` beside it.
    """
    return pd.DataFrame({(RUNG_GROUP, rung): table[rung_column(rung, RULE_AUC)] for rung in SHOWN_RUNGS})
