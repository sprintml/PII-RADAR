"""Seed derivation pins. Every synthetic value and every random-split stream depends on these."""

from src.detection_bench.common.hashing import derive_seed, digest64
from src.detection_bench.synth_profiles.rng import feistel, feistel_key


def test_derive_seed_is_pinned():
    assert derive_seed("variant", "", "p1", "email") == 15737348043969325372
    assert derive_seed("x") == 12607306744664981954


def test_digest64_is_pinned_and_differs_from_derive_seed():
    assert digest64("privasis_english|presidio|EMAIL") == 1699311502583529718
    assert digest64("x") != derive_seed("x")


def test_feistel_is_pinned():
    assert feistel(5, feistel_key("PL", "phone"), 1000) == 682
