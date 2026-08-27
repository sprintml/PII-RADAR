"""Trainer callbacks for Edit ReGen datasets."""

from typing import Any

from transformers import TrainerCallback


def _set_dataset_epoch(dataset: Any, epoch: int, seen: set[int] | None = None) -> None:
    """Propagate an epoch to generated datasets nested in dataset wrappers."""
    if dataset is None:
        return

    if seen is None:
        seen = set()
    dataset_id = id(dataset)
    if dataset_id in seen:
        return
    seen.add(dataset_id)

    set_epoch = getattr(dataset, "set_epoch", None)
    if callable(set_epoch):
        set_epoch(epoch)

    children = getattr(dataset, "datasets", None)
    if children is not None:
        for child in children:
            _set_dataset_epoch(child, epoch, seen)

    child = getattr(dataset, "dataset", None)
    if child is not None:
        _set_dataset_epoch(child, epoch, seen)


class DatasetEpochCallback(TrainerCallback):
    """Synchronize deterministic generated datasets with Trainer epochs."""

    def on_epoch_begin(self, args, state, control, train_dataloader=None, **kwargs):
        del args, kwargs
        epoch = int(float(state.epoch or 0.0) + 1e-8)
        dataset = getattr(train_dataloader, "dataset", None)
        _set_dataset_epoch(dataset, epoch)
        return control
