# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations


def is_name_type(pii_type: str) -> bool:
    return "name" in pii_type.lower()
