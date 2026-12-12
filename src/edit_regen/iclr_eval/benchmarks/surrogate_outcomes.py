# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final
import pandas as pd
from . import replaced_spans as rs
from . import structural_checks as sc
from .shapes import SAME_TYPE, is_placeholder, looks_like, shape_verdict
from .validity import GOLD, TEXT, TEXT_KINDS
PLACEHOLDER_TOKEN: Final = 'placeholder'
INVALID: Final = 'invalid'
VALID: Final = 'valid'

def categorize(surrogate: str, label: str, *, countries: sc.Countries=sc.NO_COUNTRIES, language: str | None=None) -> tuple[str, str]:
    """`(category, reason)` of one surrogate in a replaced span of the verifiable kind `label`.

    The reason names what the category rests on: the rule a failing value breaks, or the way a valid one passed
    (`structural_checks.RULE_NAMES`), or, for a wrong shape, the kind the surrogate is shaped like instead
    (`shapes.looks_like`, word shapes as `TEXT`).
    """
    if is_placeholder(surrogate):
        return (PLACEHOLDER_TOKEN, PLACEHOLDER_TOKEN)
    if all((shape_verdict(surrogate, kind) != SAME_TYPE for kind in sc.slot_kinds(label, countries))):
        kind = looks_like(surrogate)
        return (INVALID, TEXT if kind in TEXT_KINDS else kind)
    rule = sc.check(surrogate, label, countries=countries, language=language)
    return (VALID if rule in sc.ACCEPTED else INVALID, rule)


# --- Pooled outcome table and Ground Truth reference ---------------------------------------------------
# Copied verbatim from pii_masker refactor-common (working tree read 2026-12-12),
# src/benchmarks/surrogate_outcomes.py: constants at lines 55-62, 83-84, 86-95, 98; `outcome_frame` 201,
# `share_table` 207, `valid_pivot` 217, `ordered` 260, `display_names` 269. `build` (line 543) combines them:
# the replaced spans and the benchmarks' gold values (`GOLD` rows) are counted by `outcome_frame`, then
# `pooled = ordered(share_table(frame), order)` and `by_kind = ordered(valid_pivot(frame, ...), order, axis=1)`.
# Plotting and LaTeX code is not ported.
# Precedence order of the rules, and the order of the segments from the baseline up.
CATEGORIES: Final = (PLACEHOLDER_TOKEN, INVALID, VALID)
CATEGORY_NAMES: Mapping[str, str] = MappingProxyType(
    {
        PLACEHOLDER_TOKEN: "Placeholder",
        INVALID: "Invalid",
        VALID: "Valid",
    }
)
ALL_KINDS: Final = "all"
ALL_KINDS_NAME: Final = "All verifiable"

SCRUBBER: Final = rs.SCRUBBER
LABEL: Final = rs.LABEL
CATEGORY: Final = "category"
REASON: Final = "reason"
SPANS: Final = "n"
SHARE: Final = "share"
RANK: Final = "rank"
FRAME_COLUMNS: Final = (SCRUBBER, LABEL, CATEGORY, REASON, SPANS)
REASON_COLUMNS: Final = (SCRUBBER, LABEL, RANK, CATEGORY, REASON, SPANS, SHARE)
GOLD_NAME: Final = "Ground Truth"

# A (kind, system) cell needs this many replaced spans before its share is printed or drawn.
MIN_CELL_SPANS: Final = 50


def outcome_frame(classified: pd.DataFrame) -> pd.DataFrame:
    """Spans per (scrubber, kind, category, reason) of a classified span or gold frame."""
    counts = classified.groupby([SCRUBBER, LABEL, CATEGORY, REASON], dropna=False).size()
    return counts.rename(SPANS).reset_index().reindex(columns=list(FRAME_COLUMNS))


def share_table(frame: pd.DataFrame, by: Sequence[str] = (SCRUBBER,)) -> pd.DataFrame:
    """Per `by` key: the share of replaced spans in each category and their total `n`."""
    spans = frame.pivot_table(index=list(by), columns=CATEGORY, values=SPANS, aggfunc="sum", fill_value=0)
    spans = spans.reindex(columns=list(CATEGORIES), fill_value=0)
    n = spans.sum(axis=1)
    table = spans.div(n.where(n > 0), axis=0).assign(**{SPANS: n.astype(int)})
    table.columns.name = None
    return table


def valid_pivot(frame: pd.DataFrame, *, kinds: Sequence[str], min_spans: int = MIN_CELL_SPANS) -> pd.DataFrame:
    """kind x scrubber valid share, plus the pooled `ALL_KINDS` row; cells under `min_spans` replaced spans NaN."""
    by_kind = share_table(frame, by=(LABEL, SCRUBBER))
    pooled = share_table(frame).assign(**{LABEL: ALL_KINDS}).set_index(LABEL, append=True).swaplevel()
    table = pd.concat([by_kind, pooled])
    pivot = table[VALID].where(table[SPANS] >= min_spans).unstack(SCRUBBER)
    return pivot.reindex(index=[*[kind for kind in kinds if kind in pivot.index], ALL_KINDS])


def ordered(table: pd.DataFrame, order: Sequence[str], *, axis: int = 0) -> pd.DataFrame:
    """`table` with its rows (or columns) in `order`, unknown keys after them in their own order, `GOLD` last."""
    keys = list(table.index if axis == 0 else table.columns)
    known = [key for key in order if key in keys and key != GOLD]
    rest = [key for key in keys if key not in known and key != GOLD]
    final = [*known, *rest, *([GOLD] if GOLD in keys else [])]
    return table.reindex(index=final) if axis == 0 else table.reindex(columns=final)


def display_names(names: Mapping[str, str]) -> dict[str, str]:
    """`names` (an id -> display name allowlist) extended with the reference row."""
    return {**names, GOLD: GOLD_NAME}
