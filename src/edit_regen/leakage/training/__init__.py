"""OLMo2 / Gemma3 fine-tuning of the leakage target and reference models.

Modules:
    text_config  argument dataclasses, the config/leakage/models YAML registry
                 (``args_from_config``, ``parse_args``), ``infer_model_max_length``
    models       ``load_model_and_tokenizer``, ``load_pretrained_weights``
    collator     ``TextDocumentDataCollator``
    callbacks    ``FullModelEpochCheckpointCallback`` (epoch_<k> checkpoints)
    factory      ``get_trainer``
    finetune     the training entrypoint (``python -m ...training.finetune``)

Exports load lazily, so importing the collator does not pull in the Trainer.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "CHECKPOINT_FILENAME": (".models", "CHECKPOINT_FILENAME"),
    "FullModelEpochCheckpointCallback": (".callbacks", "FullModelEpochCheckpointCallback"),
    "TextDataArguments": (".text_config", "TextDataArguments"),
    "TextDocumentDataCollator": (".collator", "TextDocumentDataCollator"),
    "TextModelArguments": (".text_config", "TextModelArguments"),
    "TextTrainingArguments": (".text_config", "TextTrainingArguments"),
    "args_from_config": (".text_config", "args_from_config"),
    "get_trainer": (".factory", "get_trainer"),
    "infer_model_max_length": (".text_config", "infer_model_max_length"),
    "load_model_and_tokenizer": (".models", "load_model_and_tokenizer"),
    "load_pretrained_weights": (".models", "load_pretrained_weights"),
    "parse_args": (".text_config", "parse_args"),
    "resolve_config": (".text_config", "resolve_config"),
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
