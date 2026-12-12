"""Dataset construction by task name (ported from ``src/onion_scrub/data/factory.py``).

``data_args`` is any object with ``tasks`` (a comma-separated string of
registry names) and, for ``*_ref`` tasks, ``reference_idx``.
"""

from typing import Optional

from torch.utils.data import ConcatDataset
from transformers import PreTrainedTokenizer

from src.edit_regen.data.collator import TextDocumentDataCollator

from .registry import dataset_registry, instantiate_dataset


def _task_names(args):
    if not isinstance(args.tasks, str):
        raise ValueError("data_args.tasks must be a comma-separated string.")
    task_names = [task.strip() for task in args.tasks.split(",") if task.strip()]
    if not task_names:
        raise ValueError("data_args.tasks must contain at least one dataset name.")
    unknown = [task for task in task_names if task not in dataset_registry()]
    if unknown:
        raise KeyError(f"Unknown dataset task names: {unknown}")
    return task_names


def build_dataset(
    args,
    tokenizer: PreTrainedTokenizer = None,
    model_max_length: Optional[int] = None,
) -> ConcatDataset:
    """Concatenate the datasets of ``args.tasks``, each truncated to ``model_max_length`` tokens."""
    return ConcatDataset(
        [
            instantiate_dataset(task, args=args, tokenizer=tokenizer, max_length=model_max_length)
            for task in _task_names(args)
        ]
    )


def get_dataset_and_collator(data_args, tokenizer, model_max_length: Optional[int] = None):
    """Build the configured datasets and the text collator."""
    dataset = build_dataset(data_args, tokenizer=tokenizer, model_max_length=model_max_length)
    return dataset, TextDocumentDataCollator(tokenizer=tokenizer, mlm=False)
