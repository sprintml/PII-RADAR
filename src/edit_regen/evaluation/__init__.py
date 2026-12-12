"""Reusable evaluation APIs for Edit ReGen models."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "evaluate_detection_phase": ".regen",
    "evaluate_gate_model": ".regen",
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
