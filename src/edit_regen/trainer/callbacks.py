"""Trainer callbacks for Edit ReGen datasets."""

from typing import Any

from transformers import PrinterCallback, ProgressCallback, TrainerCallback


_CONSOLE_LOG_KEYS = frozenset(
    {
        "loss",
        "profile_token_accuracy",
        "eval_loss",
        "epoch",
        "train_loss",
        "train_runtime",
        "train_samples_per_second",
        "train_steps_per_second",
        "eval_runtime",
        "eval_samples_per_second",
        "eval_steps_per_second",
    }
)


def _console_logs(logs: dict | None) -> dict:
    """Return a compact display copy without changing integration payloads."""
    if logs is None:
        return {}
    selected = {
        key: value for key, value in logs.items() if key in _CONSOLE_LOG_KEYS
    }
    return selected


class CompactProgressCallback(ProgressCallback):
    """Render compact tqdm logs without changing integration payloads."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        return super().on_log(
            args,
            state,
            control,
            logs=_console_logs(logs),
            **kwargs,
        )


class CompactPrinterCallback(PrinterCallback):
    """Render compact plain logs when tqdm is disabled."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        return super().on_log(
            args,
            state,
            control,
            logs=_console_logs(logs),
            **kwargs,
        )


def use_compact_console_logging(trainer) -> None:
    """Replace only Trainer's console callback; integrations retain full logs."""
    if trainer.args.disable_tqdm:
        trainer.remove_callback(PrinterCallback)
        trainer.add_callback(CompactPrinterCallback)
    else:
        trainer.remove_callback(ProgressCallback)
        trainer.add_callback(CompactProgressCallback)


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


class StopAtStepCallback(TrainerCallback):
    """End training at a fixed optimizer step without shortening the run it belongs to.

    ``max_steps`` would also shrink the learning-rate schedule to the cut; this
    leaves the schedule and the data order those of the full run and only
    stops early, so a truncated run is the full run's prefix.
    """

    def __init__(self, stop_at_step: int) -> None:
        self.stop_at_step = int(stop_at_step)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop_at_step:
            control.should_training_stop = True
        return control
