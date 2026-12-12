"""Extraction rates, extracted bits and the surrogate ladder (`cli.extraction`, `extraction.*`)."""

import pytest

from tests.iclr_eval.builders import targets  # skips without the iclr-eval extra
from src.edit_regen.iclr_eval.cli import extraction
from src.edit_regen.iclr_eval.extraction import surrogates as s, tables as t


def test_extraction_rates_bits_and_ladder():
    result = extraction(targets())
    key = ('regen_lora_2x', 'all')
    assert result['fnr'].loc[key, t.FNR] == 50
    assert result['auc'].loc[key, t.AUC] == 1
    assert result['kbit'].loc[key, (s.FN_READING, t.EXTRACTED_KBIT)] == pytest.approx(20 * 32 / 1000)
    assert {'matched_all_survivors', 'matched_local_misses', 'ladder', 'ladder_pooled'} <= result.keys()


def test_duplicate_targets_rejected():
    rows = targets()
    with pytest.raises(ValueError, match='Duplicate'):
        extraction([*rows, rows[0]])
