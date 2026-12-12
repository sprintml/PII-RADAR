# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Final
RANK: Final = 'rank'
VALUE: Final = 'value'
SPANS: Final = 'spans'
SHARE: Final = 'share'
CUMULATIVE: Final = 'cumulative'
TOTAL: Final = 'n'
DISTINCT: Final = 'distinct'
TOP_RANKS: Final = 100

def rank_rows(counter: Mapping[str, int], *, top: int=TOP_RANKS) -> list[dict[str, object]]:
    """The `top` most frequent values of one cell: rank, value, spans, share, lift over an even pool, running share."""
    ranked = Counter(counter).most_common()
    total = sum((count for _, count in ranked))
    if total == 0:
        return []
    rows = []
    running = 0
    for rank, (value, spans) in enumerate(ranked[:top], start=1):
        running += spans
        rows.append({RANK: rank, VALUE: value, SPANS: spans, SHARE: spans / total, CUMULATIVE: running / total, TOTAL: total, DISTINCT: len(ranked)})
    return rows
