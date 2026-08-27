"""Canonical serialization for trained Edit ReGen model state."""

from __future__ import annotations

import os
from pathlib import Path

import torch

MODEL_CHECKPOINT_FILENAME = "model.pth"


def resolve_model_checkpoint(checkpoint_path: str | Path) -> Path:
    """Resolve a checkpoint file or directory under the ``model.pth`` contract."""
    path = Path(checkpoint_path)
    if path.name == MODEL_CHECKPOINT_FILENAME:
        candidate = path
    elif path.is_dir():
        candidate = path / MODEL_CHECKPOINT_FILENAME
    elif path.is_file() or path.suffix:
        raise ValueError(
            f"Model checkpoints must be named {MODEL_CHECKPOINT_FILENAME!r}: {path}"
        )
    else:
        candidate = path / MODEL_CHECKPOINT_FILENAME

    if not candidate.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {candidate}")
    return candidate


def save_model_checkpoint(model, output_dir: str | Path) -> Path:
    """Atomically save a complete CPU state dictionary as ``model.pth``."""
    destination = Path(output_dir) / MODEL_CHECKPOINT_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f"{destination.suffix}.tmp")
    state_dict = {
        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
    }
    try:
        torch.save(state_dict, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_model_checkpoint(model, checkpoint_path: str | Path) -> Path:
    """Load a canonical checkpoint into a compatible model and return its path."""
    path = resolve_model_checkpoint(checkpoint_path)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise TypeError(f"Checkpoint {path} does not contain a state dictionary")

    matched = set(state_dict).intersection(model.state_dict())
    if not matched:
        raise ValueError(
            f"No checkpoint keys from {path} match the selected model; "
            f"examples: {list(state_dict)[:10]}"
        )
    incompatible = model.load_state_dict(state_dict, strict=False)
    print(f"Initialized model from checkpoint: {path}")
    print(f"  Matched keys: {len(matched)}")
    print(f"  Missing keys: {len(incompatible.missing_keys)}")
    print(f"  Unexpected keys: {len(incompatible.unexpected_keys)}")
    return path
