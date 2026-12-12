# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
import numpy as np
import pandas as pd
from ..common.plot_utils import FANCY_NAMES
from .runs import CONTROL_SCRUBBER, SIMILARITY_COLUMN
CHANCE_LABEL = 'chance'
ALL_TYPES = 'all'
RUN_KEY = 'scrubber'
RANDOM_CONTROL_PREFIX = 'random_'
SCRUBBER_ORDER = (CONTROL_SCRUBBER, 'presidio', 'presidio_t07', 'piiranha', 'scrubadub', 'privacy_filter', 'openpipe', 'privasis_cleaner', 'privasis_cleaner_masked', 'privasis_cleaner_4b', 'privasis_cleaner_4b_masked', 'privasis_cleaner_replace', 'privasis_cleaner_4b_replace', 'anonymizer_0_6b', 'anonymizer_1_7b', 'anonymizer_4b', 'anonymizer_4b_masked', 'openpipe_regen', 'regen_lora_2x', 'regen_lora_2x_masked', 'regen_ip_gurom', 'regen_final', 'regen_text', 'regen_text_canaries', 'random_presidio', 'random_piiranha', 'random_privacy_filter', 'random_openpipe', 'random_privasis_cleaner', 'random_privasis_cleaner_4b', 'random_anonymizer_4b', 'random_openpipe_regen')
DISPLAY_NAMES = MappingProxyType({**FANCY_NAMES, 'presidio': 'Presidio', 'openpipe': 'OpenPipe (redact)', 'privasis_cleaner': 'Privasis Cleaner 0.6B', 'privasis_cleaner_4b': 'Privasis Cleaner 4B', CONTROL_SCRUBBER: 'Unscrubbed', CHANCE_LABEL: 'Chance (shuffled pairs)', 'regen_text_canaries': 'ReGen-Text + canaries (09-17)', 'anonymizer_4b_masked': 'Anonymizer 4B (mask)', 'regen_lora_2x_masked': 'ReGen LoRA 2x (mask)', 'privasis_cleaner_masked': 'Privasis Cleaner 0.6B (mask)', 'privasis_cleaner_4b_masked': 'Privasis Cleaner 4B (mask)', 'regen_ip_gurom': 'ReGen (IP fine-tune)', 'regen_lora_2x': 'ReGen (LoRA 2x)', 'random_presidio': 'Random (Presidio)', 'random_piiranha': 'Random (Piiranha)', 'random_privacy_filter': 'Random (OPF)', 'random_openpipe': 'Random (OpenPipe redact)', 'random_privasis_cleaner': 'Random (Privasis 0.6B)', 'random_privasis_cleaner_4b': 'Random (Privasis 4B)', 'random_anonymizer_4b': 'Random (Anonymizer 4B)', 'random_openpipe_regen': 'Random (OpenPipe)'})

def threshold_series(records: pd.DataFrame, threshold: Threshold) -> pd.Series:
    """The threshold each record is judged at: `threshold` itself, or its PII type's entry of a mapping."""
    if isinstance(threshold, Mapping):
        per_record = records['pii_type'].map(threshold)
        missing = sorted(set(records.loc[per_record.isna(), 'pii_type']))
        if missing:
            raise KeyError(f'no calibrated threshold for PII types {missing}')
        return per_record.astype(float)
    return pd.Series(float(threshold), index=records.index)

def extracted_flags(records: pd.DataFrame, threshold: Threshold, metric: str=SIMILARITY_COLUMN) -> pd.Series:
    """`metric >= threshold` per record."""
    return records[metric] >= threshold_series(records, threshold)

def order_scrubbers(table: pd.DataFrame) -> pd.DataFrame:
    """Rows in `SCRUBBER_ORDER` (control first), unknown scrubbers sorted after them, the chance row last.

    A `(scrubber, ...)` MultiIndex is ordered by its scrubber level, the other levels kept in their existing order.
    """
    scrubbers = table.index.get_level_values(0) if isinstance(table.index, pd.MultiIndex) else table.index
    present = set(scrubbers)
    ordered = [scrubber for scrubber in SCRUBBER_ORDER if scrubber in present]
    extras = sorted(present - set(SCRUBBER_ORDER) - {CHANCE_LABEL})
    tail = [CHANCE_LABEL] if CHANCE_LABEL in present else []
    rank_by_scrubber = {scrubber: rank for rank, scrubber in enumerate(ordered + extras + tail)}
    return table.iloc[np.argsort([rank_by_scrubber[scrubber] for scrubber in scrubbers], kind='stable')]
