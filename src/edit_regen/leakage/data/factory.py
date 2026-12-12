"""Dataset construction by task name (ported from ``src/onion_scrub/data/factory.py``).

``data_args`` is any object with ``tasks`` (a comma-separated string of
registry names) and, for ``*_ref`` tasks, ``reference_idx``.
"""

from typing import Optional

from torch.utils.data import ConcatDataset
from transformers import PreTrainedTokenizer

from .registry import datasets, instantiate_dataset


def _task_names(args):
    if not isinstance(args.tasks, str):
        raise ValueError("data_args.tasks must be a comma-separated string.")
    task_names = [task.strip() for task in args.tasks.split(",") if task.strip()]
    if not task_names:
        raise ValueError("data_args.tasks must contain at least one dataset name.")
    unknown = [task for task in task_names if task not in datasets]
    if unknown:
        raise KeyError(f"Unknown dataset task names: {unknown}")
    return task_names


def build_dataset(
    args,
    tokenizer: PreTrainedTokenizer = None,
    model_max_length: Optional[int] = None,
) -> ConcatDataset:
    """Concatenate the datasets of ``args.tasks``, each truncated to ``model_max_length`` tokens."""
    task_datasets = []
    for task in _task_names(args):
        dataset = instantiate_dataset(
            task,
            args=args,
            tokenizer=tokenizer,
            max_length=model_max_length,
        )
        task_datasets.append(dataset)
    return ConcatDataset(task_datasets)


def get_dataset_and_collator(
    data_args,
    tokenizer,
    model_max_length: Optional[int] = None,
    *,
    regen: bool = False,
):
    """Build the configured datasets and the text collator.

    The collator is the training package's ``TextDocumentDataCollator``. ``regen``
    is kept from the source signature; the ReGen collator is not part of the
    leakage pipeline, so ``regen=True`` is rejected.
    """
    if regen:
        raise ValueError("The leakage pipeline has no ReGen collator; call with regen=False.")
    # Imported here: the training package imports this module lazily too.
    from src.edit_regen.leakage.training.collator import TextDocumentDataCollator

    dataset = build_dataset(
        data_args, tokenizer=tokenizer, model_max_length=model_max_length
    )
    data_collator = TextDocumentDataCollator(tokenizer=tokenizer, mlm=False)
    return dataset, data_collator
