"""Reusable evaluation APIs for Edit ReGen models."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "MatchedShuffledConditioningEvaluation": ".conditioning",
    "ShuffledConditioningDataset": ".conditioning",
    "evaluate_matched_shuffled_conditioning": ".conditioning",
    "CopyEditMetrics": ".regen",
    "PIITypeMetrics": ".regen",
    "ProfileConditionedMetrics": ".regen",
    "evaluate_configured_regen": ".regen",
    "evaluate_configured_profile_ddim": ".ddim",
    "evaluate_profile_conditioned_regen": ".regen",
    "evaluate_regen_copy_gate": ".regen",
    "PackedProfileTargets": ".variational",
    "PredictionHasher": ".variational",
    "ReconstructionAccumulator": ".variational",
    "TokenCrossEntropy": ".variational",
    "align_profile_logits": ".variational",
    "deterministic_draw_seed": ".variational",
    "deterministic_standard_normal": ".variational",
    "evaluate_supplied_states": ".variational",
    "largest_equal_length_indices": ".variational",
    "mean_token_cross_entropy": ".variational",
    "pack_profile_targets": ".variational",
    "DEFAULT_NEAR_COLLISION_THRESHOLD": ".generation",
    "DEPENDENCY_PAIRS": ".generation",
    "FIELD_TYPES": ".generation",
    "GENERATION_METRICS_VERSION": ".generation",
    "IDENTIFIER_FIELDS": ".generation",
    "CollisionIndex": ".generation",
    "CollisionResult": ".generation",
    "GenerationMetrics": ".generation",
    "ParsedProfile": ".generation",
    "ReferenceCalibration": ".generation",
    "parse_eos_truncated_profile": ".generation",
    "parse_profile_text": ".generation",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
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
