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
    "build_data_bundle": (".factory", "build_data_bundle"),
    "DataBundle": (".factory", "DataBundle"),
    "DataMode": (".factory", "DataMode"),
    "ConfiguredTask": (".factory", "ConfiguredTask"),
    "get_dataset_and_collator": (".factory", "get_dataset_and_collator"),
    "task_names": (".factory", "task_names"),
    "resolve_single_task": (".factory", "resolve_single_task"),
    "TASKS": (".registry", "TASKS"),
    "instantiate_task": (".registry", "instantiate_task"),
    "load_task_catalog": (".registry", "load_task_catalog"),
    "TaskCatalog": (".registry", "TaskCatalog"),
    "resolve_target": (".registry", "resolve_target"),
    "PrivasisEvalDataset": (".profiles.evaluation", "PrivasisEvalDataset"),
    "AI4PrivacyEvalDataset": (".pii_masking", "AI4PrivacyEvalDataset"),
    "PROFILE_KEYS": (".contracts", "PROFILE_KEYS"),
    "CachedPrivasisProfileDataset": (
        ".profiles.reconstruction",
        "CachedPrivasisProfileDataset",
    ),
    "build_privasis_profile_cache": (
        ".profiles.reconstruction",
        "build_privasis_profile_cache",
    ),
    "CachedPairedPrivasisProfileDataset": (
        ".profiles.paired",
        "CachedPairedPrivasisProfileDataset",
    ),
    "build_paired_profile_cache": (
        ".profiles.paired",
        "build_paired_profile_cache",
    ),
    "format_profile": (".profiles.reconstruction", "format_profile"),
    "SyntheticPIIGenerator": (".synthetic.generator", "SyntheticPIIGenerator"),
    "SyntheticPIIEvaluationDataset": (
        ".synthetic.generator",
        "SyntheticPIIEvaluationDataset",
    ),
    "SyntheticPIITrainingDataset": (
        ".synthetic.generator",
        "SyntheticPIITrainingDataset",
    ),
    "CachedSyntheticPIITextDataset": (
        ".synthetic.cache",
        "CachedSyntheticPIITextDataset",
    ),
    "build_cache": (".synthetic.cache", "build_cache"),
    "CachedProfileConditionedSyntheticDataset": (
        ".synthetic.conditioned",
        "CachedProfileConditionedSyntheticDataset",
    ),
    "build_profile_conditioned_cache": (
        ".synthetic.conditioned",
        "build_profile_conditioned_cache",
    ),
    "format_target_profile": (
        ".synthetic.conditioned",
        "format_target_profile",
    ),
    "TextDocumentDataset": (".text_document", "TextDocumentDataset"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from error
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
