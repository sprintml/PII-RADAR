# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

TEXT = 'TEXT'
TEXT_KINDS = frozenset({'PERSON_NAME', 'CITY', 'COUNTRY', 'STREET', 'ADDRESS', 'USERNAME'})
# The reference row's key: pii_masker's validity.py imports it from variety.py:42 (`GOLD = "gold"`).
GOLD = 'gold'
