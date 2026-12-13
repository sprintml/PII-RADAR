"""Folding and search primitives. The literals are pinned from the pre-refactor code."""

import numpy as np
import pytest

from src.detection_bench.common.text import NON_ALNUM_RE, digit_pattern, is_ascii_foldable, match_view, strip_marks
from src.detection_bench.pii_quality import gazetteers

WORDS = ("Genève", "Москва", "北京", "Straße", "Łódź", "Ærø", "O'Brien-Smith")


@pytest.mark.parametrize(
    "word, gazetteer, coherence, email",
    [
        ("Genève", "geneve", "geneve", "geneve"),
        ("Москва", "москва", "москва", "москва"),
        ("北京", "北京", "北京", "北京"),
        ("Straße", "strasse", "strasse", "strasse"),
        ("Łódź", "łodz", "łodz", "lodz"),
        ("Ærø", "ærø", "ærø", "aero"),
        ("O'Brien-Smith", "o brien smith", "obriensmith", "obriensmith"),
    ],
)
def test_the_three_folds_keep_their_own_post_processing(word, gazetteer, coherence, email):
    assert " ".join(NON_ALNUM_RE.sub(" ", strip_marks(word)).split()) == gazetteer
    assert NON_ALNUM_RE.sub("", strip_marks(word)) == coherence
    assert NON_ALNUM_RE.sub("", strip_marks(word, ascii_fold=True)) == email


@pytest.mark.parametrize(
    "word, foldable",
    [("Genève", True), ("Москва", False), ("北京", False), ("Straße", True), ("Łódź", False), ("Ærø", False)],
)
def test_is_ascii_foldable_rejects_undecomposable_letters(word, foldable):
    assert is_ascii_foldable(word) is foldable


def test_gazetteer_keys_are_unchanged():
    """These uint64s are the keys baked into the reference arrays on disk."""
    assert [int(x) for x in gazetteers.build_set(WORDS)] == [
        3077767294525522148,
        7757513711929187968,
        9411604014217335813,
        9814435819353828228,
        10716137399118588006,
        13519349046723444968,
        17081228983918622528,
    ]
    assert gazetteers.digest("Genève") == np.uint64(3840156136424172314)


def test_digit_pattern():
    assert digit_pattern("ab12") is None
    pattern = digit_pattern("+48 600-123-456")
    assert pattern is not None
    assert pattern.search("call 48600123456 now")
    assert pattern.search("call 48 600 123 456 now")
    assert not pattern.search("call 148600123456 now")


def test_match_view_keeps_offsets():
    text = "Dr. Chiu S.\xa0Lin‑X"
    view = match_view(text)
    assert len(view) == len(text)
    assert view == "Dr. Chiu S. Lin-X"
