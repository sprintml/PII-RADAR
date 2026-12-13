"""Folding, search and shape primitives. The literals are pinned from the pre-refactor code."""

import numpy as np
import pytest

from src.detection_bench.common.text import (
    NON_ALNUM_RE,
    ascii_name_token,
    digit_pattern,
    find_all,
    is_ascii_foldable,
    is_latin_script,
    match_view,
    shape_signature,
    strip_marks,
)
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


@pytest.mark.parametrize(
    "word, token",
    [("Genève", "geneve"), ("Москва", ""), ("Straße", "strasse"), ("Łódź", "lodz"), ("Ærø", "aero"), ("O'Brien-Smith", "obriensmith")],
)
def test_ascii_name_token(word, token):
    assert ascii_name_token(word) == token


@pytest.mark.parametrize(
    "word, foldable, latin",
    [
        ("Genève", True, True),
        ("Москва", False, False),
        ("北京", False, False),
        ("Straße", True, True),
        ("Łódź", False, True),
        ("Ærø", False, True),
    ],
)
def test_the_two_latin_predicates_differ_on_undecomposable_letters(word, foldable, latin):
    assert is_ascii_foldable(word) is foldable
    assert is_latin_script(word) is latin


def test_find_all_honours_boundaries_and_claims():
    text = "Ann Annette 1234 x1234 Ann"
    assert find_all(text, "Ann", [], require_boundary=False) == [(0, 3), (4, 7), (23, 26)]
    assert find_all(text, "Ann", [], require_boundary=True) == [(0, 3), (23, 26)]
    assert find_all(text, "1234", [], require_boundary=True) == [(12, 16)]
    assert find_all(text, "Ann", [(0, 5)], require_boundary=False) == [(23, 26)]


def test_find_all_treats_superscripts_as_boundaries():
    assert find_all("Kenji Nguyen¹ wrote", "Nguyen", [], require_boundary=True) == [(6, 12)]


def test_digit_pattern():
    assert digit_pattern("ab12") is None
    pattern = digit_pattern("+48 600-123-456")
    assert pattern is not None
    assert pattern.search("call 48600123456 now")
    assert pattern.search("call 48 600 123 456 now")
    assert not pattern.search("call 148600123456 now")


@pytest.mark.parametrize(
    "value, expected",
    [
        ("+48 600-123-456", "+DD DDD-DDD-DDD"),
        ("john.doe@x.com", "AAAA.AAA@A.AAA"),
        ("Łódź 90-001", "AAAA DD-DDD"),
        ("EH7 4DR", "AAD DAA"),
    ],
)
def test_shape_signature(value, expected):
    assert shape_signature(value) == expected


def test_match_view_keeps_offsets():
    text = "Dr. Chiu S.\xa0Lin‑X"
    view = match_view(text)
    assert len(view) == len(text)
    assert view == "Dr. Chiu S. Lin-X"
