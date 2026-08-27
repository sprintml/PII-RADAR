"""Dataset construction helpers for Edit ReGen."""

from __future__ import annotations

from torch.utils.data import ConcatDataset
from transformers import PreTrainedTokenizerBase

from .collator import RegenTextDocumentDataCollator, TextDocumentDataCollator
from .registry import DATASETS, instantiate_task


def task_names(args) -> list[str]:
    """Parse configured tasks and reject empty, duplicate, or unknown names."""
    if not isinstance(args.tasks, str):
        raise ValueError("data_args.tasks must be a comma-separated string")
    names = [task.strip() for task in args.tasks.split(",") if task.strip()]
    if not names:
        raise ValueError("data_args.tasks must contain at least one dataset name")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate dataset task names: {duplicates}")
    unknown = sorted(name for name in names if name not in DATASETS)
    if unknown:
        raise KeyError(f"Unknown dataset task names: {unknown}")
    return names


def build_dataset(
    args,
    tokenizer: PreTrainedTokenizerBase | None = None,
    model_max_length: int | None = None,
) -> ConcatDataset:
    datasets = [
        instantiate_task(
            name,
            args=args,
            tokenizer=tokenizer,
            max_length=model_max_length,
        )
        for name in task_names(args)
    ]
    return ConcatDataset(datasets)


def get_dataset_and_collator(
    data_args,
    tokenizer,
    model_max_length: int | None = None,
    *,
    regen: bool = False,
):
    dataset = build_dataset(
        data_args, tokenizer=tokenizer, model_max_length=model_max_length
    )
    collator_class = RegenTextDocumentDataCollator if regen else TextDocumentDataCollator
    return dataset, collator_class(tokenizer=tokenizer, mlm=False)
