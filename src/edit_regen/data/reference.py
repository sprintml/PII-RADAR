"""Deterministic reference-model splits owned by Edit ReGen."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np

REFERENCE_SPLIT_SEED = 42


def _require_non_negative_int(value: Any, name: str) -> int:
    if value is None:
        raise ValueError(f"{name} must be provided")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def resolve_reference_idx(
    dataset_config: Mapping[str, Any], reference_idx: int | None = None
) -> int:
    return _require_non_negative_int(
        dataset_config.get("reference_idx") if reference_idx is None else reference_idx,
        "reference_idx",
    )


def resolve_reference_pool_size(
    dataset_config: Mapping[str, Any], total_samples: int | None = None
) -> int:
    configured_size = dataset_config.get("num_samples")
    if configured_size is None:
        if total_samples is None:
            raise ValueError(
                "num_samples must be present when total_samples is not provided"
            )
        return _require_non_negative_int(total_samples, "total_samples")
    configured_size = _require_non_negative_int(configured_size, "num_samples")
    if total_samples is None:
        return configured_size
    return min(configured_size, _require_non_negative_int(total_samples, "total_samples"))


def selected_indices_for_reference(
    pool_size: int,
    reference_idx: int,
    *,
    split_seed: int = REFERENCE_SPLIT_SEED,
) -> list[int]:
    """Return one sorted half of a deterministic shuffled index pool."""
    pool_size = _require_non_negative_int(pool_size, "pool_size")
    reference_idx = _require_non_negative_int(reference_idx, "reference_idx")
    indices = np.arange(pool_size)
    rng = np.random.RandomState(split_seed + reference_idx // 2)
    rng.shuffle(indices)
    indices = indices[: len(indices) - len(indices) % 2]
    midpoint = len(indices) // 2
    selected = indices[:midpoint] if reference_idx % 2 == 0 else indices[midpoint:]
    return sorted(int(index) for index in selected)


def iter_reference_data_indices(
    dataset_config: Mapping[str, Any],
    reference_idx: int | None = None,
    *,
    total_samples: int | None = None,
    split_seed: int = REFERENCE_SPLIT_SEED,
) -> Iterator[int]:
    yield from selected_indices_for_reference(
        resolve_reference_pool_size(dataset_config, total_samples),
        resolve_reference_idx(dataset_config, reference_idx),
        split_seed=split_seed,
    )


def get_reference_data_indices(*args, **kwargs) -> list[int]:
    return list(iter_reference_data_indices(*args, **kwargs))


class ReferenceUserSplitMixin:
    """Select users with the source algorithm's pairwise complementary bits."""

    _reference_split_seed = REFERENCE_SPLIT_SEED

    def __init__(self, *args, reference_idx=None, **kwargs):
        data_args = kwargs.get("args")
        configured_idx = getattr(data_args, "reference_idx", None)
        if configured_idx is not None:
            reference_idx = configured_idx
        self.reference_idx = _require_non_negative_int(reference_idx, "reference_idx")
        super().__init__(*args, **kwargs)

    @classmethod
    def _shuffle_users_for_pair(
        cls, unique_users: Sequence[str], pair_idx: int
    ) -> list[str]:
        indices = np.arange(len(unique_users))
        rng = np.random.RandomState(cls._reference_split_seed + pair_idx)
        rng.shuffle(indices)
        return [unique_users[index] for index in indices]

    def get_user_to_bits(self, metadata) -> dict[str, list[int]]:
        unique_users = sorted({item.get("user_id", "unknown") for item in metadata})
        if len(unique_users) % 2:
            raise ValueError(
                "Reference splits require an even number of unique users; "
                f"got {len(unique_users)}"
            )
        bit_width = 2 * (self.reference_idx // 2 + 1)
        user_to_bits = {user: [0] * bit_width for user in unique_users}
        for pair_idx in range(bit_width // 2):
            shuffled = self._shuffle_users_for_pair(unique_users, pair_idx)
            midpoint = len(shuffled) // 2
            for user in shuffled[:midpoint]:
                user_to_bits[user][2 * pair_idx] = 1
            for user in shuffled[midpoint:]:
                user_to_bits[user][2 * pair_idx + 1] = 1
        return user_to_bits
