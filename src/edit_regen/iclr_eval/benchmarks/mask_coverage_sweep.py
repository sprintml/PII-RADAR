# Metric subset extracted from pii_masker; see PROVENANCE.json.
# Added after the 2026-09-25 snapshot from pii_masker `refactor-common` (commit 0cecc09, 2026-11-06):
# `POOLED_BENCHMARK`, `INCOMPLETE_GOLD_METRICS` and `blank_incomplete_gold` from src/benchmarks/mask_coverage_sweep.py;
# `pooled_rows` transcribes the pooled group of that module's `sweep_frame` together with the missing-benchmark rule of
# src/benchmarks/mask_coverage.py `_pooled_scores`, over this package's metrics frame (one row per benchmark and
# scrubber with `{metric}_micro` / `{metric}_macro` columns) instead of the original per-mode table cells.
from __future__ import annotations

import math

import pandas as pd

from . import mask_coverage
from .registry import SINGLE_PERSON_BENCHMARKS

# The tables' last column group, carried in the frame as one more benchmark.
POOLED_BENCHMARK = 'complete_gold'
INCOMPLETE_GOLD_METRICS = frozenset({'precision', 'f1'})
_RATE_SUFFIXES = ('_micro', '_macro')


def _metric(column: str) -> str | None:
    """`precision`, `recall` or `f1` for a rate column of the metrics frame, else None."""
    for suffix in _RATE_SUFFIXES:
        name = column.removesuffix(suffix)
        if name != column and name in mask_coverage.METRICS + mask_coverage.F1_METRICS:
            return 'precision' if name.endswith('_precision') else 'f1' if name.endswith('_f1') else 'recall'
    return None


def blank_incomplete_gold(frame: pd.DataFrame) -> pd.DataFrame:
    """`INCOMPLETE_GOLD_METRICS` dropped wherever the gold is incomplete, leaving recall.

    SPY and Privasis annotate one person per document, so the PII their gold never names is scored as a false
    positive: precision and F1 there measure the annotation, not the system, and reporting them invites a
    comparison that means nothing. Recall survives -- a gold span that exists is still either covered or not --
    which is why only the two metrics are dropped and not the benchmarks.

    The counts stay untouched, and `POOLED_BENCHMARK`, which already sums the complete-gold benchmarks alone, is
    unaffected. (Port: the original frame holds one `precision` and one `f1` column; here every micro and macro
    precision/F1 column of the metrics frame is blanked.)
    """
    incomplete = frame.incomplete_gold.to_numpy(dtype=bool)
    return frame.assign(**{column: frame[column].mask(incomplete)
                           for column in frame if _metric(column) in INCOMPLETE_GOLD_METRICS})


def pooled_rows(frame: pd.DataFrame) -> list[dict]:
    """One `POOLED_BENCHMARK` row per scrubber: the counts of the complete-gold benchmarks summed, then the rates.

    The complete-gold benchmarks are those of `frame` outside `SINGLE_PERSON_BENCHMARKS`; with none there is no row.
    Micro rates come from the summed `mask_coverage.POOLED_COUNTS`, as in the masking tables' `Micro avg` column
    group; the other additive counts (documents, evidence and gold coverage) are summed alongside. A scrubber
    missing one of the complete-gold benchmarks has no comparable total, so its row carries no counts or rates.
    Macro rates are not defined for the pool and are left empty.
    """
    if frame.empty:
        return []
    complete = sorted(set(frame.benchmark) - SINGLE_PERSON_BENCHMARKS)
    if not complete:
        return []
    labels = ('benchmark', 'scrubber', 'copy_threshold', 'kind_scope', 'incomplete_gold')
    additive = [column for column in frame if column not in labels and _metric(column) is None
                and pd.api.types.is_numeric_dtype(frame[column])]
    rows = []
    for system in dict.fromkeys(frame.scrubber):
        subset = frame[frame.scrubber.eq(system) & frame.benchmark.isin(complete)]
        base = dict(benchmark=POOLED_BENCHMARK, scrubber=system, copy_threshold=frame.copy_threshold.iloc[0],
                    kind_scope=frame.kind_scope.iloc[0])
        if set(complete) <= set(subset.benchmark):
            totals = {column: int(subset[column].sum()) for column in additive}
            pooled = mask_coverage.rates({key: totals.get(key, 0) for key in mask_coverage.POOLED_COUNTS})
            base.update(totals, **{f'{key}_micro': value for key, value in pooled.items()})
        else:
            base.update({f'{key}_micro': math.nan for key in mask_coverage.METRICS})
        rows.append(dict(base, incomplete_gold=False))
    return rows
