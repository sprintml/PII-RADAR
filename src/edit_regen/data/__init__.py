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
    "PrivasisEvalDataset": (".profiles.evaluation", "PrivasisEvalDataset"),
    "AI4PrivacyEvalDataset": (".pii_masking", "AI4PrivacyEvalDataset"),
    "SPYEvalDataset": (".spy", "SPYEvalDataset"),
    "ExternalPIIEvalDataset": (".external_pii", "ExternalPIIEvalDataset"),
    "ResolvedRecord": (".external_pii", "ResolvedRecord"),
    "token_positions_for_spans": (
        ".pii_positions",
        "token_positions_for_spans",
    ),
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
    "paired_arrow_schema": (".profiles.paired", "paired_arrow_schema"),
    "CachedPooledProfileDataset": (
        ".profiles.pool",
        "CachedPooledProfileDataset",
    ),
    "build_pooled_profile_cache": (
        ".profiles.pool",
        "build_pooled_profile_cache",
    ),
    "verify_pool_sources": (".profiles.pool", "verify_pool_sources"),
    "TEN_M_PROFILE_KEYS": (".contracts", "TEN_M_PROFILE_KEYS"),
    "TEN_M_PROFILE_SCHEMA": (".contracts", "TEN_M_PROFILE_SCHEMA"),
    "ProfileSchema": (".contracts", "ProfileSchema"),
    "resolve_profile_keys": (".contracts", "resolve_profile_keys"),
    # Note: `render_profile` below is direct_profile's dependency-ordered
    # renderer. The schema-parameterized one lives in .profiles.serialization
    # and is imported from there directly to keep this name unambiguous.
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
    "canonical_audit_tokens": (".direct_profile", "canonical_audit_tokens"),
    "canonicalize_dependency_text": (
        ".direct_profile",
        "canonicalize_dependency_text",
    ),
    "canonical_annotations_from_values": (
        ".direct_profile",
        "canonical_annotations_from_values",
    ),
    "DEPENDENCY_PROFILE_KEYS": (".direct_profile", "DEPENDENCY_PROFILE_KEYS"),
    "DirectProfileDataset": (".direct_profile", "DirectProfileDataset"),
    "format_layout_prompt": (".direct_profile", "format_layout_prompt"),
    "parse_dependency_profile_text": (
        ".direct_profile",
        "parse_dependency_profile_text",
    ),
    "ProfileCausalCollator": (".direct_profile", "ProfileCausalCollator"),
    "render_profile": (".direct_profile", "render_profile"),
    "tokenize_dependency_profile": (
        ".direct_profile",
        "tokenize_dependency_profile",
    ),
    "value_lengths_from_annotations": (
        ".direct_profile",
        "value_lengths_from_annotations",
    ),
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
