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
    "TextDocumentDataCollator": (".collator", "TextDocumentDataCollator"),
    "build_dataset": (".factory", "build_dataset"),
    "get_dataset_and_collator": (".factory", "get_dataset_and_collator"),
    "task_names": (".factory", "task_names"),
    "DATASETS": (".registry", "DATASETS"),
    "instantiate_task": (".registry", "instantiate_task"),
    "load_dataset_registry": (".registry", "load_dataset_registry"),
    "resolve_target": (".registry", "resolve_target"),
    "ReferenceUserSplitMixin": (".reference", "ReferenceUserSplitMixin"),
    "selected_indices_for_reference": (
        ".reference",
        "selected_indices_for_reference",
    ),
    "PrivasisEvalDataset": (".privasis_eval", "PrivasisEvalDataset"),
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
    "TextDocumentDataset": (".text_document", "TextDocumentDataset"),
    "TextDocumentReferenceDataset": (
        ".text_document",
        "TextDocumentReferenceDataset",
    ),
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
