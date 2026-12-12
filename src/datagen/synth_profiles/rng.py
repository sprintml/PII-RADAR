"""Deterministic index permutation and seed derivation.

`feistel` is an injective permutation of a record's index, so globally-unique fields decode it
rather than drawing from a shared pool. `variant_choice` hashes the profile id outside the RNG
stream, so adding a variant does not shift any other field. Nothing here uses Python's `hash()`,
so results do not depend on `PYTHONHASHSEED`.
"""

from __future__ import annotations

import hashlib

import numpy as np

from ..common.hashing import derive_seed  # noqa: F401

_DIGEST_BYTES = 8
_FEISTEL_ROUNDS = 4


def generator_for(*parts: object) -> np.random.Generator:
    """A numpy `Generator` seeded from `derive_seed`."""
    return np.random.Generator(np.random.PCG64(derive_seed(*parts)))


def random_string(rng: np.random.Generator, alphabet: str, length: int) -> str:
    """`length` characters drawn uniformly from `alphabet` in one vectorized draw; nothing is drawn for `length <= 0`."""
    if length <= 0:
        return ""
    return "".join(alphabet[i] for i in rng.integers(0, len(alphabet), size=length))


def _round_bits(domain: int) -> int:
    """The smallest even bit width (minimum 4) whose space holds `domain`; even because the halves must match."""
    bits = max(4, int(domain - 1).bit_length())
    return bits + (bits & 1)


def _round_function(key: bytes, round_index: int, value: int, mask: int) -> int:
    hasher = hashlib.blake2b(key, digest_size=_DIGEST_BYTES)
    hasher.update(round_index.to_bytes(1, "big"))
    hasher.update(value.to_bytes(8, "big"))
    return int.from_bytes(hasher.digest(), "big") & mask


def feistel_key(*parts: object) -> bytes:
    """The key for one permutation; a different key gives an unrelated permutation."""
    hasher = hashlib.blake2b(digest_size=16)
    for part in parts:
        hasher.update(str(part).encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.digest()


def feistel(index: int, key: bytes, domain: int) -> int:
    """Permute `index` within `[0, domain)`, bijectively and statelessly.

    A balanced Feistel network is a permutation of `[0, 2**bits)`, and cycle-walking back into the
    domain keeps it a permutation of the domain itself, so distinct inputs never collide.
    """
    if not 0 <= index < domain:
        raise ValueError(f"index {index} outside domain {domain}")
    bits = _round_bits(domain)
    half = bits // 2
    mask = (1 << half) - 1

    value = index
    # Bounded only as a guard against an edit breaking the permutation property.
    for _ in range(1 << 20):
        left, right = value >> half, value & mask
        for round_index in range(_FEISTEL_ROUNDS):
            left, right = right, left ^ _round_function(key, round_index, right, mask)
        value = (left << half) | right
        if value < domain:
            return value
    raise RuntimeError(f"cycle walking did not converge for domain {domain}")


def variant_choice(profile_id: str, field: str, n_variants: int, *, salt: object = "") -> int:
    """The rendering variant for this field, hashed from the profile id so it is independent of the RNG stream."""
    if n_variants < 1:
        raise ValueError("n_variants must be positive")
    return derive_seed("variant", salt, profile_id, field) % n_variants


def weighted_allocation(weight_by_key: dict[str, float], total: int) -> dict[str, int]:
    """Split `total` across keys exactly in proportion to their weights (largest remainder, sorted keys)."""
    if total < 0:
        raise ValueError("total must be non-negative")
    keys = sorted(weight_by_key)
    total_weight = sum(weight_by_key[key] for key in keys)
    if total_weight <= 0:
        raise ValueError("weights must sum to a positive value")

    exact = {key: total * weight_by_key[key] / total_weight for key in keys}
    counts = {key: int(exact[key]) for key in keys}
    remainder = total - sum(counts.values())
    # Ties break on the key name, keeping the split deterministic.
    for key in sorted(keys, key=lambda k: (-(exact[k] - counts[k]), k))[:remainder]:
        counts[key] += 1
    return counts

