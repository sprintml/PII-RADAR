"""ReGen copy/edit evaluation.

The GPU phase is ``python -m src.edit_regen.evaluate``: it composes a run's
Hydra config, builds one dataset task, scores it, writes the frozen
``<task>_*_metrics.json``, and — when ``evaluation.artifact_dir`` is set — a
per-run artifact directory of per-record Arrow counters plus a manifest.

The CPU phase derives the report's CSV tables from those counters and needs no
GPU, no model and no Hydra:

    python -m src.edit_regen.evaluation.regen metrics --run-dir <dir>
    python -m src.edit_regen.evaluation.regen report --root evaluation_outputs/artifacts

It runs inline at the end of the GPU job as well; the subcommand exists so the
tables can be re-derived without repeating the GPU work.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "CopyEditMetrics": ".accumulators",
    "PIITypeMetrics": ".accumulators",
    "ProfileConditionedMetrics": ".accumulators",
    "evaluate_regen_copy_gate": ".loops",
    "evaluate_profile_conditioned_regen": ".loops",
    "evaluate_configured_regen": ".configured",
    "compute_metrics": ".metrics",
    "finalize_artifacts": ".configured",
    "load_evaluation_model": ".configured",
    "build_report_bundle": ".report",
    "artifact_run_directory": ".artifacts",
    "per_record_rows": ".records",
    "record_identifiers": ".records",
    "RecordWriter": ".writer",
    "AI4PRIVACY_TASKS": ".gate",
    "DETECTION_ELIGIBLE_TASKS": ".gate",
    "DETECTION_TASKS": ".gate",
    "HOLDOUT_TASK": ".gate",
    "MULTILINGUAL_TASK": ".gate",
    "VALIDATION_TASK": ".gate",
    "evaluate_gate_model": ".gate",
    "gate_rates": ".gate",
    "load_gate_dataset": ".gate",
    "select_validation_threshold": ".gate",
    "validate_thresholds": ".gate",
    "evaluate_gold_span_replacement": ".replacement",
    "evaluate_regeneration_model": ".replacement",
    "replacement_decoder_metadata": ".replacement",
    "resolve_replacement_configuration": ".replacement",
    "token_edit_distance": ".replacement",
    # Private names that are imported directly by tests, experiments and the
    # Hydra entry point; they must stay resolvable at this path.
    "_pii_type_masks": ".masks",
    "pii_type_masks": ".masks",
    "_output_path": ".reporting",
    "_print_results": ".reporting",
    "_format_rate": ".reporting",
}

__all__ = [name for name in _EXPORTS if not name.startswith("_")] + ["artifacts"]


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        if name in {"artifacts", "metrics", "records", "report", "writer"}:
            module = import_module(f".{name}", __name__)
            globals()[name] = module
            return module
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


# Aliases used by the package-level lazy export table, which needs names that do
# not collide across evaluation submodules.
def compute_regen_metrics(*args: Any, **kwargs: Any) -> Any:
    """Write the regen metric CSVs; see :func:`.metrics.compute_metrics`."""
    return import_module(".metrics", __name__).compute_metrics(*args, **kwargs)


def build_regen_report(*args: Any, **kwargs: Any) -> Any:
    """Roll up several tasks; see :func:`.report.build_report_bundle`."""
    return import_module(".report", __name__).build_report_bundle(*args, **kwargs)
