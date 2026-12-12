"""Member / non-member splits of Long Stories (Short) per scrubber treatment, and the datasets over them.

Modules:
    treatments     the paper's treatments: source scrubber output, build recipe, PII floor
    splits         split-building primitives (seed-123 split, PII floor, value masking,
                   random-selection counterparts)
    build_splits   CLI rebuilding SPLITS_ROOT/<treatment>/text_pretrain_{members,non_members}.json
                   (``python -m src.edit_regen.leakage.data.build_splits --help``)
    text_document  ``TextDocumentDataset``, ``TextDocumentReferenceDataset`` (reference_idx IN/OUT)
    registry       ``datasets`` / ``load_dataset_registry``: config/leakage/datasets/*.yaml
    factory        ``build_dataset``, ``get_dataset_and_collator``
    pii_positions  PII placeholder spans -> token positions

Exports load lazily, so the split builder imports neither torch nor transformers.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "TaskDataset": (".base", "TaskDataset"),
    "TextDocumentDataset": (".text_document", "TextDocumentDataset"),
    "TextDocumentReferenceDataset": (".text_document", "TextDocumentReferenceDataset"),
    "MSpRInTReferenceMixin": (".text_document", "MSpRInTReferenceMixin"),
    "build_dataset": (".factory", "build_dataset"),
    "get_dataset_and_collator": (".factory", "get_dataset_and_collator"),
    "datasets": (".registry", "datasets"),
    "load_dataset_registry": (".registry", "load_dataset_registry"),
    "instantiate_dataset": (".registry", "instantiate_dataset"),
    "DATASET_CONFIG_DIR": (".registry", "DATASET_CONFIG_DIR"),
    "TREATMENTS": (".treatments", "TREATMENTS"),
    "PII_KEYS": (".pii_positions", "PII_KEYS"),
    "PII_PLACEHOLDER_KEYS": (".pii_positions", "PII_PLACEHOLDER_KEYS"),
    "replace_placeholders_with_spans": (".pii_positions", "replace_placeholders_with_spans"),
    "token_positions_for_pii_spans": (".pii_positions", "token_positions_for_pii_spans"),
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
