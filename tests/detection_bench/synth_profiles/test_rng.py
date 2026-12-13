"""The permutation and seed-derivation guarantees the whole build rests on.

If `feistel` is not a bijection the uniqueness of e-mails, phone numbers, cards and identifiers is
lost silently -- nothing downstream would notice until a duplicate turned up in 10M records. If any
of it depends on `PYTHONHASHSEED`, a shard rebuilt in another process produces different data.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from src.detection_bench.synth_profiles.rng import (
    derive_seed,
    feistel,
    feistel_key,
    variant_choice,
    weighted_allocation,
)


@pytest.mark.parametrize("domain", [1, 2, 7, 16, 17, 100, 1000, 4096, 10_007])
def test_feistel_is_a_bijection(domain: int) -> None:
    key = feistel_key("seed", "PL", "phone")
    permuted = [feistel(index, key, domain) for index in range(domain)]
    assert sorted(permuted) == list(range(domain)), "every index must map to a distinct point in the domain"


def test_feistel_rejects_out_of_domain_indices() -> None:
    key = feistel_key("seed")
    with pytest.raises(ValueError):
        feistel(10, key, 10)


def test_feistel_keys_give_unrelated_permutations() -> None:
    domain = 512
    left = [feistel(i, feistel_key("seed", "email"), domain) for i in range(domain)]
    right = [feistel(i, feistel_key("seed", "phone"), domain) for i in range(domain)]
    assert left != right, "per-field keys must not produce the same ordering"


def test_feistel_scatters_consecutive_indices() -> None:
    """Index-derived values must not look sequential, or the set carries an obvious fingerprint."""
    key = feistel_key("seed", "US", "credit_card_number")
    consecutive = [feistel(index, key, 1_000_000) for index in range(64)]
    adjacent = sum(abs(b - a) < 16 for a, b in zip(consecutive, consecutive[1:]))
    assert adjacent <= 2


def test_derive_seed_is_order_sensitive_and_unambiguous() -> None:
    assert derive_seed("a", "b") != derive_seed("b", "a")
    # The null separator is what stops ("ab", "c") and ("a", "bc") colliding.
    assert derive_seed("ab", "c") != derive_seed("a", "bc")


@pytest.mark.parametrize("n_variants", [1, 2, 7])
def test_variant_choice_is_in_range_and_stable(n_variants: int) -> None:
    choices = {variant_choice(f"p{i:05d}", "phone_number", n_variants) for i in range(200)}
    assert choices <= set(range(n_variants))
    assert variant_choice("p00001", "phone_number", n_variants) == variant_choice(
        "p00001", "phone_number", n_variants
    )


def test_variant_choice_differs_across_fields() -> None:
    ids = [f"p{i:05d}" for i in range(500)]
    phone = [variant_choice(i, "phone_number", 6) for i in ids]
    card = [variant_choice(i, "credit_card_number", 6) for i in ids]
    assert phone != card, "one record must not use the same variant index for every field"


def test_variant_choice_spreads_across_variants() -> None:
    counts = [0] * 6
    for index in range(6000):
        counts[variant_choice(f"p{index:05d}", "phone_number", 6)] += 1
    assert min(counts) > 700, f"variant distribution is lopsided: {counts}"


def test_weighted_allocation_sums_exactly() -> None:
    counts = weighted_allocation({"US": 3.0, "PL": 1.0, "MT": 0.25}, 1000)
    assert sum(counts.values()) == 1000
    assert counts["US"] > counts["PL"] > counts["MT"]


def test_weighted_allocation_is_order_independent() -> None:
    forward = weighted_allocation({"A": 1.0, "B": 2.0, "C": 3.0}, 101)
    backward = weighted_allocation({"C": 3.0, "B": 2.0, "A": 1.0}, 101)
    assert forward == backward


def test_no_pythonhashseed_dependence() -> None:
    """Python salts `hash()` per process; anything derived from it would break shard rebuilds."""
    program = (
        "from src.detection_bench.synth_profiles.rng import derive_seed, feistel, feistel_key, variant_choice;"
        "print(derive_seed('seed', 'PL', 7),"
        "feistel(11, feistel_key('seed', 'email'), 1009),"
        "variant_choice('p00042', 'phone_number', 6))"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin", "PYTHONPATH": "."},
        ).stdout
        for seed in ("0", "12345")
    }
    assert len(outputs) == 1, "output changed with PYTHONHASHSEED"
