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
    "ReplacementRegenDataCollator": (
        ".collator",
        "ReplacementRegenDataCollator",
    ),
    "ProfileTextDocumentDataCollator": (
        ".collator",
        "ProfileTextDocumentDataCollator",
    ),
    "SampledCanvasProfileTextDocumentDataCollator": (
        ".collator",
        "SampledCanvasProfileTextDocumentDataCollator",
    ),
    "TextDocumentDataCollator": (".collator", "TextDocumentDataCollator"),
    "VAEProfileDDIMDataCollator": (
        ".collator",
        "VAEProfileDDIMDataCollator",
    ),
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
    "CachedNaturalProfileDataset": (".natural", "CachedNaturalProfileDataset"),
    "PrivasisEvalDataset": (".profiles.evaluation", "PrivasisEvalDataset"),
    "format_profile": (".profiles.evaluation", "format_profile"),
    "AI4PrivacyEvalDataset": (".pii_masking", "AI4PrivacyEvalDataset"),
    "SPYEvalDataset": (".spy", "SPYEvalDataset"),
    "ExternalPIIEvalDataset": (".external_pii", "ExternalPIIEvalDataset"),
    "ResolvedRecord": (".external_pii", "ResolvedRecord"),
    "token_positions_for_spans": (
        ".pii_positions",
        "token_positions_for_spans",
    ),
    "PROFILE_KEYS": (".contracts", "PROFILE_KEYS"),
    "TEN_M_PROFILE_KEYS": (".contracts", "TEN_M_PROFILE_KEYS"),
    "TEN_M_PROFILE_SCHEMA": (".contracts", "TEN_M_PROFILE_SCHEMA"),
    "ProfileSchema": (".contracts", "ProfileSchema"),
    "resolve_profile_keys": (".contracts", "resolve_profile_keys"),
    "CachedPooledProfileDataset": (
        ".profiles.pool",
        "CachedPooledProfileDataset",
    ),
    "build_pooled_profile_cache": (
        ".profiles.pool",
        "build_pooled_profile_cache",
    ),
    "paired_arrow_schema": (".profiles.pool", "paired_arrow_schema"),
    "verify_pool_sources": (".profiles.pool", "verify_pool_sources"),
    "annotate_offsets": (".profiles.serialization", "annotate_offsets"),
    "render_profile": (".profiles.serialization", "render_profile"),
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
