"""Public data APIs, loaded lazily to keep preprocessing imports lightweight."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "TaskDataset": (".base", "TaskDataset"),
    "RegenTextDocumentDataCollator": (
        ".collator",
        "RegenTextDocumentDataCollator",
    ),
    "ProfileConditionedRegenDataCollator": (
        ".collator",
        "ProfileConditionedRegenDataCollator",
    ),
    "ProfileTextDocumentDataCollator": (
        ".collator",
        "ProfileTextDocumentDataCollator",
    ),
    "TextDocumentDataCollator": (".collator", "TextDocumentDataCollator"),
    "build_dataset": (".factory", "build_dataset"),
    "get_dataset_and_collator": (".factory", "get_dataset_and_collator"),
    "task_names": (".factory", "task_names"),
    "TASKS": (".registry", "TASKS"),
    "instantiate_task": (".registry", "instantiate_task"),
    "load_task_catalog": (".registry", "load_task_catalog"),
    "resolve_target": (".registry", "resolve_target"),
    "PrivasisEvalDataset": (".privasis_eval", "PrivasisEvalDataset"),
    "PROFILE_KEYS": (".privasis_profiles", "PROFILE_KEYS"),
    "CachedPrivasisProfileDataset": (
        ".privasis_profiles",
        "CachedPrivasisProfileDataset",
    ),
    "build_privasis_profile_cache": (
        ".privasis_profiles",
        "build_privasis_profile_cache",
    ),
    "CachedPairedPrivasisProfileDataset": (
        ".privasis_profile_pairs",
        "CachedPairedPrivasisProfileDataset",
    ),
    "build_paired_profile_cache": (
        ".privasis_profile_pairs",
        "build_paired_profile_cache",
    ),
    "format_profile": (".privasis_profiles", "format_profile"),
    "SyntheticPIIGenerator": (".synthetic_pii", "SyntheticPIIGenerator"),
    "SyntheticPIIEvaluationDataset": (
        ".synthetic_pii",
        "SyntheticPIIEvaluationDataset",
    ),
    "SyntheticPIITrainingDataset": (
        ".synthetic_pii",
        "SyntheticPIITrainingDataset",
    ),
    "SyntheticPIITextDataset": (".synthetic_pii", "SyntheticPIITextDataset"),
    "CachedSyntheticPIITextDataset": (
        ".synthetic_pii_cache",
        "CachedSyntheticPIITextDataset",
    ),
    "build_cache": (".synthetic_pii_cache", "build_cache"),
    "CachedProfileConditionedSyntheticDataset": (
        ".profile_conditioned_synthetic",
        "CachedProfileConditionedSyntheticDataset",
    ),
    "build_profile_conditioned_cache": (
        ".profile_conditioned_synthetic",
        "build_profile_conditioned_cache",
    ),
    "format_target_profile": (
        ".profile_conditioned_synthetic",
        "format_target_profile",
    ),
    "TextDocumentDataset": (".text_document", "TextDocumentDataset"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
