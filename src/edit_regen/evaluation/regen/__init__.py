"""ReGen detection evaluation.

The ReGen models are scored on detection alone: whether the copy gate marks the
PII the editor targets, over the benchmarks in ``config/tasks/regen_eval.yaml``.
Nothing here decodes what the editor would write. The one measurement of
replacement quality is the gold-span CTC diagnostic the training loop records
beside its validation (``trainer.replacement_callbacks``); it is a training
signal, not a benchmark.

    python -m src.edit_regen.evaluate preset=regen/text_profile_ctc \
        evaluation.phase=detection evaluation.target_ckpt_path=...

``phase=detection`` scores the transfer benchmarks, or the tasks named;
``phase=gate`` scores one AI4Privacy task and selects a threshold on English
validation only. Both record the whole copy-threshold grid -- the sweep is a
broadcast axis over probabilities the same forward pass produced -- so every
aggregate and every per-type recall is a curve rather than one number, and only
selection is restricted. Every task writes its own
``<task>_<phase>_metrics.json``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "AI4PRIVACY_TASKS": ".gate",
    "DEGENERATE_FPR": ".gate",
    "DEGENERATE_RECALL": ".gate",
    "DETECTION_ELIGIBLE_TASKS": ".gate",
    "DETECTION_TASKS": ".gate",
    "DETECTION_THRESHOLDS": ".gate",
    "HOLDOUT_TASK": ".gate",
    "MULTILINGUAL_TASK": ".gate",
    "VALIDATION_TASK": ".gate",
    "eligible_thresholds": ".gate",
    "evaluate_gate_model": ".gate",
    "gate_rates": ".gate",
    "load_gate_dataset": ".gate",
    "select_validation_threshold": ".gate",
    "validate_thresholds": ".gate",
    "DETECTION_PHASES": ".detection",
    "HOLDOUT_RECORD_COUNT": ".detection",
    "SCHEMA_VERSION": ".detection",
    "evaluate_detection_phase": ".detection",
    "load_evaluation_model": ".detection",
    "pii_type_masks": ".masks",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
