"""Fixtures shared by the data tests."""

import pytest

from tests.support.tokenizers import word_level_tokenizer


@pytest.fixture
def ab_tokenizer():
    """PAD 0, UNK 1, `a` 2, `b` 3, right padding: ids the collator rows are written in."""
    return word_level_tokenizer("a", "b")
