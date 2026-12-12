# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Collection
from .scope import claimed_kinds

def claimed_scope(scrubber: str, kinds: Collection[str] | None=None) -> frozenset[str]:
    """The kinds `scrubber` promises, narrowed to `kinds` when a shared scope is in force."""
    claimed = claimed_kinds(scrubber)
    return claimed if kinds is None else claimed & frozenset(kinds)
