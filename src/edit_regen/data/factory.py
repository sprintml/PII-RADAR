"""Dataset construction helpers for Edit ReGen."""

from __future__ import annotations

from torch.utils.data import ConcatDataset
from transformers import PreTrainedTokenizerBase

from .collator import (
    ProfileConditionedRegenDataCollator,
    ProfileTextDocumentDataCollator,
    RegenTextDocumentDataCollator,
    TextDocumentDataCollator,
)
from .registry import TASKS, instantiate_task


def task_names(args) -> list[str]:
    """Normalize configured tasks and reject empty, duplicate, or unknown names."""
    if isinstance(args.tasks, str):
        names = [task.strip() for task in args.tasks.split(",") if task.strip()]
    elif isinstance(args.tasks, (list, tuple)):
        names = [task.strip() for task in args.tasks if isinstance(task, str)]
        if len(names) != len(args.tasks) or any(not task for task in names):
            raise ValueError("data_args.tasks must contain non-empty task names")
    else:
        raise ValueError("data_args.tasks must be a task name or list of names")
    if not names:
        raise ValueError("data_args.tasks must contain at least one dataset name")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate dataset task names: {duplicates}")
    unknown = sorted(name for name in names if name not in TASKS)
    if unknown:
        raise KeyError(f"Unknown dataset task names: {unknown}")
    return names


def build_dataset(
    args,
    tokenizer: PreTrainedTokenizerBase | None = None,
    encoder_tokenizer: PreTrainedTokenizerBase | None = None,
) -> ConcatDataset:
    datasets = [
        instantiate_task(
            name,
            args=args,
            tokenizer=tokenizer,
            encoder_tokenizer=encoder_tokenizer,
        )
        for name in task_names(args)
    ]
    return ConcatDataset(datasets)


def get_dataset_and_collator(
    data_args,
    tokenizer,
    *,
    regen: bool = False,
    profile_encoding: bool = False,
    profile_conditioned_regen: bool = False,
    encoder_tokenizer=None,
):
    if sum((regen, profile_encoding, profile_conditioned_regen)) > 1:
        raise ValueError("Text collator modes are mutually exclusive")
    dataset = build_dataset(
        data_args,
        tokenizer=tokenizer,
        encoder_tokenizer=encoder_tokenizer,
    )
    if profile_conditioned_regen:
        collator_class = ProfileConditionedRegenDataCollator
    elif regen:
        collator_class = RegenTextDocumentDataCollator
    elif profile_encoding:
        collator_class = ProfileTextDocumentDataCollator
    else:
        collator_class = TextDocumentDataCollator
    collator_kwargs = {"tokenizer": tokenizer, "mlm": False}
    if profile_encoding or profile_conditioned_regen:
        collator_kwargs["encoder_tokenizer"] = encoder_tokenizer
    return dataset, collator_class(**collator_kwargs)
