"""Reusable evaluation APIs for Edit ReGen models."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "CopyEditMetrics": ".regen",
    "PIITypeMetrics": ".regen",
    "ProfileConditionedMetrics": ".regen",
    "evaluate_configured_regen": ".regen",
    "evaluate_profile_conditioned_regen": ".regen",
    "evaluate_regen_copy_gate": ".regen",
    "DEFAULT_NEAR_COLLISION_THRESHOLD": ".generation",
    "DATE_FIELDS": ".generation",
    "DEPENDENCY_PAIRS": ".generation",
    "FIELD_TYPES": ".generation",
    "GENERATION_METRICS_VERSION": ".generation",
    "CollisionIndex": ".generation",
    "CollisionResult": ".generation",
    "GenerationMetrics": ".generation",
    "ParsedProfile": ".generation",
    "ReferenceCalibration": ".generation",
    "parse_eos_truncated_profile": ".generation",
    "parse_profile_text": ".generation",
    "InventoryScorer": ".formats",
    "mine_inventory": ".formats",
    "write_inventory": ".formats",
    "SEMANTIC_FIELDS": ".semantics",
    "semantic_valid": ".semantics",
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
