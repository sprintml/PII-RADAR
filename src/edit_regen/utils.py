"""Small runtime helpers required by standalone Edit ReGen."""

from __future__ import annotations

import csv
import json
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch


def in_slurm_job() -> bool:
    return bool(os.environ.get("SLURM_JOB_ID"))


def model_device() -> torch.device:
    """Choose CUDA only inside a Slurm allocation."""
    if in_slurm_job() and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 2137) -> None:
    """Seed CPU state everywhere and CUDA state only under Slurm."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if in_slurm_job():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def prepare_sample(data: Any, device, dtype=None) -> Any:
    """Recursively move tensors while preserving container types."""
    if isinstance(data, Mapping):
        return type(data)(
            {key: prepare_sample(value, device, dtype) for key, value in data.items()}
        )
    if isinstance(data, tuple):
        return tuple(prepare_sample(value, device, dtype) for value in data)
    if isinstance(data, list):
        return [prepare_sample(value, device, dtype) for value in data]
    if isinstance(data, torch.Tensor):
        if dtype is not None:
            data = data.to(dtype=dtype)
        return data.to(device)
    return data


def prepare_model_for_inference(model, training_args=None):
    """Disable checkpointing, enable cache, and enter evaluation mode."""
    del training_args
    try:
        model.gradient_checkpointing_disable()
    except (AttributeError, NotImplementedError):
        pass
    model.eval()
    model.config.use_cache = True
    return model


def run_training(trainer, training_args) -> None:
    """Run or resume Trainer and persist its state."""
    output_dir = Path(training_args.output_dir)
    has_checkpoint = any(output_dir.glob("checkpoint-*"))
    if has_checkpoint and training_args.resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()
    trainer.model.config.use_cache = True


def _csv_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def save_pii_results_to_csv(pii_records: list[dict], output_path: str | Path) -> None:
    """Write PII records without pulling pandas into the environment."""
    if not pii_records:
        print(f"No PII records to save for {output_path}")
        return
    fieldnames = list(
        dict.fromkeys(key for record in pii_records for key in record.keys())
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for record in pii_records:
            writer.writerow({key: _csv_value(record.get(key)) for key in fieldnames})
    print(f"Saved {len(pii_records)} rows to {destination}")
