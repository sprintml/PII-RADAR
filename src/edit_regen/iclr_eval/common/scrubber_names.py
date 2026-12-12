# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

import re
PRESIDIO = 'presidio'
PRESIDIO_VARIANT_RE = re.compile('^presidio_t(\\d+)$')
REWRITE_SCRUBBERS = frozenset({'privasis_cleaner', 'privasis_cleaner_4b', 'privasis_cleaner_4b_replace', 'privasis_cleaner_replace', 'anonymizer_0_6b', 'anonymizer_1_7b', 'anonymizer_4b', 'openpipe_regen', 'regen', 'regen_cosine', 'regen_text', 'regen_text_eq_fft', 'regen_lora64', 'regen_lora_eq', 'regen_lora_full', 'regen_lora_2x', 'regen_lora8', 'regen_lora8_2x', 'regen_lora8_10x', 'regen_ip_gurom', 'regen_final', 'gemma4_e4b_replace', 'qwen38_27b_replace', 'shinrai_pii'})
ANONYMIZER_PREFIX = 'anonymizer_'
FAKER_SUFFIX = '_faker'

def base_scrubber(name: str) -> str:
    """`presidio_t07` and `presidio_faker` -> `presidio`; every other name is its own base."""
    stem = name[:-len(FAKER_SUFFIX)] if is_faker_regen(name) else name
    return PRESIDIO if PRESIDIO_VARIANT_RE.match(stem) else stem

def is_faker_regen(name: str) -> bool:
    return name.endswith(FAKER_SUFFIX)

def is_rewrite_scrubber(name: str) -> bool:
    return is_faker_regen(name) or base_scrubber(name) in REWRITE_SCRUBBERS

def is_anonymizer(name: str) -> bool:
    return name.startswith(ANONYMIZER_PREFIX)
