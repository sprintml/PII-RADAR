"""Reusable evaluation APIs for Edit ReGen models."""

from __future__ import annotations

from importlib import import_module
from typing import Any


__all__ = [
    "CopyEditMetrics",
    "PIITypeMetrics",
    "ProfileConditionedMetrics",
    "evaluate_configured_regen",
    "evaluate_profile_conditioned_regen",
    "evaluate_regen_copy_gate",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(".regen", __name__), name)
    globals()[name] = value
    return value
from .profile_reconstruction import (
    ProfileReconstructionEvaluation,
    evaluate_profile_reconstruction,
    largest_equal_length_cohort,
)

__all__ += [
    "ProfileReconstructionEvaluation",
    "evaluate_profile_reconstruction",
    "largest_equal_length_cohort",
]
