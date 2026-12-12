# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
FANCY_NAMES: Mapping[str, str] = MappingProxyType({'presidio_t07': 'Presidio', 'piiranha': 'Piiranha', 'privacy_filter': 'OPF', 'openpipe_regen': 'OpenPipe', 'privasis_cleaner_replace': 'Privasis Cl. 0.6B', 'privasis_cleaner_4b_replace': 'Privasis Cl. 4B', 'anonymizer_4b': 'Anonymizer 4B', 'regen_final': 'ReGen (final)', 'regen_lora_2x': 'ReGen (LoRA 2x)'})
