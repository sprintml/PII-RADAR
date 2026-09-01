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
        "ddim/diffusion_loss",
        "ddim/timestep_min",
        "ddim/timestep_mean",
        "ddim/timestep_max",
        "ddim/snr_low_loss",
        "ddim/snr_mid_loss",
        "ddim/snr_high_loss",
        "ddim/target_velocity_rms",
        "ddim/predicted_velocity_rms",
        "ddim/noisy_latent_rms",
        "ddim/posterior_mean",
        "ddim/posterior_std",
        "ddim/posterior_l2_norm",
        "ddim/active_coordinate_count",
        "eval_ddim_loss",
        "eval_normalized_mean_drift",
        "eval_diagonal_std_error",
        "eval_sliced_wasserstein",
        "eval_finite_sample_rate",
    }
)


def _console_logs(logs: dict | None) -> dict:
    """Return the intentionally small subset rendered in terminal logs."""
    if logs is None:
        return {}
    selected = {
        key: value for key, value in logs.items() if key in _CONSOLE_LOG_KEYS
    }
    if any(key.startswith("ddim/") for key in logs):
        for key in ("learning_rate", "grad_norm"):
            if key in logs:
                selected[key] = logs[key]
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
