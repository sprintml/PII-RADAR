"""Matched-versus-shuffled profile-conditioning evaluation controls."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

from torch import Tensor
from torch.utils.data import Dataset

from .regen import (
    ProfileConditionedMetrics,
    evaluate_profile_conditioned_regen,
)


def _copy_condition_value(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.clone()
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return tuple(value)
    return value


def _deterministic_derangement(size: int, seed: int) -> tuple[int, ...]:
    """Return a seeded permutation with no fixed points."""
    size = int(size)
    if size < 2:
        raise ValueError("A shuffled conditioning control requires at least two rows")
    order = list(range(size))
    random.Random(int(seed)).shuffle(order)
    return tuple(order[(position + 1) % size] for position in range(size))


def _validate_permutation(
    permutation: Sequence[int], size: int
) -> tuple[int, ...]:
    values = tuple(permutation)
    if len(values) != int(size):
        raise ValueError("conditioning permutation must match the dataset length")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise TypeError("conditioning permutation must contain integers")
    if set(values) != set(range(int(size))):
        raise ValueError("conditioning permutation must be a permutation of dataset indices")
    if any(index == value for index, value in enumerate(values)):
        raise ValueError("conditioning permutation must have no fixed points")
    return values


class ShuffledConditioningDataset(Dataset):
    """View a conditioned dataset with deterministic target-profile shuffling.

    Story tokens, labels, and PII annotations come from the original row. Only
    the profile-conditioning fields are taken from another row. The source
    dataset must be index-stable and expose ``encoder_input_ids``; optional
    ``encoder_attention_mask`` and ``encoder_length`` fields are shuffled too.
    """

    _CONDITIONING_FIELDS = (
        "encoder_input_ids",
        "encoder_attention_mask",
        "encoder_length",
    )

    def __init__(
        self,
        dataset: Dataset,
        *,
        seed: int = 21_337,
        permutation: Sequence[int] | None = None,
    ) -> None:
        self.dataset = dataset
        size = len(dataset)
        self.permutation = _validate_permutation(
            permutation if permutation is not None else _deterministic_derangement(size, seed),
            size,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        original = self.dataset[index]
        replacement = self.dataset[self.permutation[index]]
        if not isinstance(original, Mapping) or not isinstance(replacement, Mapping):
            raise TypeError("Conditioned datasets must return mapping samples")
        if "encoder_input_ids" not in original or "encoder_input_ids" not in replacement:
            raise KeyError("Conditioned samples must contain encoder_input_ids")

        sample = dict(original)
        for field in self._CONDITIONING_FIELDS:
            if field in replacement:
                sample[field] = _copy_condition_value(replacement[field])
        return sample


def _metric_deltas(matched: Any, shuffled: Any) -> Any:
    """Recursively calculate numeric matched-minus-shuffled metric deltas."""
    if isinstance(matched, Mapping) and isinstance(shuffled, Mapping):
        keys = sorted(set(matched) | set(shuffled))
        return {
            str(key): _metric_deltas(matched.get(key), shuffled.get(key))
            for key in keys
        }
    if isinstance(matched, Real) and isinstance(shuffled, Real):
        if isinstance(matched, bool) or isinstance(shuffled, bool):
            return None
        return matched - shuffled
    return None


@dataclass(frozen=True)
class MatchedShuffledConditioningEvaluation:
    """Results for aligned and deliberately misaligned profile conditions."""

    matched: ProfileConditionedMetrics
    shuffled: ProfileConditionedMetrics
    permutation: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        matched = self.matched.to_dict()
        shuffled = self.shuffled.to_dict()
        return {
            "matched": matched,
            "shuffled": shuffled,
            "deltas": _metric_deltas(matched, shuffled),
            "delta_definition": "matched_minus_shuffled",
            "profiles": len(self.permutation),
        }


def evaluate_matched_shuffled_conditioning(
    *,
    model,
    dataset: Dataset,
    collator,
    device,
    batch_size: int = 16,
    dataloader_num_workers: int = 1,
    copy_threshold: float = 0.5,
    show_progress: bool = True,
    seed: int = 21_337,
    permutation: Sequence[int] | None = None,
    record_sinks: Mapping[str, Any] | None = None,
) -> MatchedShuffledConditioningEvaluation:
    """Evaluate identical stories with matched and shuffled target profiles.

    The underlying evaluator remains authoritative for copy/edit, replacement,
    story, and per-PII-type metrics. The shuffled route changes only profile
    conditioning, so any metric delta is attributable to condition alignment
    subject to the caller's dataset and permutation design.
    """
    if len(dataset) < 2:
        raise ValueError("Matched/shuffled evaluation requires at least two rows")
    from .regen.artifacts import ROUTE_MATCHED, ROUTE_SHUFFLED

    sinks = dict(record_sinks or {})
    shuffled_dataset = ShuffledConditioningDataset(
        dataset,
        seed=seed,
        permutation=permutation,
    )
    matched = evaluate_profile_conditioned_regen(
        model=model,
        dataset=dataset,
        collator=collator,
        device=device,
        batch_size=batch_size,
        dataloader_num_workers=dataloader_num_workers,
        copy_threshold=copy_threshold,
        show_progress=show_progress,
        record_sink=sinks.get(ROUTE_MATCHED),
        route=ROUTE_MATCHED,
    )
    shuffled = evaluate_profile_conditioned_regen(
        model=model,
        dataset=shuffled_dataset,
        collator=collator,
        device=device,
        batch_size=batch_size,
        dataloader_num_workers=dataloader_num_workers,
        copy_threshold=copy_threshold,
        show_progress=show_progress,
        record_sink=sinks.get(ROUTE_SHUFFLED),
        route=ROUTE_SHUFFLED,
    )
    if matched.gate.sample_count != shuffled.gate.sample_count:
        raise RuntimeError("Matched and shuffled evaluations covered different rows")
    return MatchedShuffledConditioningEvaluation(
        matched=matched,
        shuffled=shuffled,
        permutation=shuffled_dataset.permutation,
    )


__all__ = [
    "MatchedShuffledConditioningEvaluation",
    "ShuffledConditioningDataset",
    "evaluate_matched_shuffled_conditioning",
]
