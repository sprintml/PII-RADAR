"""Canonical serialization for trained Edit ReGen model state."""

from __future__ import annotations

import os
from collections.abc import Mapping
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
    """Atomically save a full model or an adapter-aware checkpoint."""
    destination = Path(output_dir) / MODEL_CHECKPOINT_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f"{destination.suffix}.tmp")
    checkpoint_state = getattr(model, "checkpoint_state_dict", None)
    checkpoint_metadata = getattr(model, "checkpoint_metadata", None)
    if callable(checkpoint_state) and callable(checkpoint_metadata):
        state_dict = checkpoint_state()
        payload = {
            "metadata": checkpoint_metadata(),
            "state_dict": {
                name: tensor.detach().cpu() for name, tensor in state_dict.items()
            },
        }
    else:
        payload = {
            name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
        }
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_model_checkpoint(model, checkpoint_path: str | Path) -> Path:
    """Load a canonical checkpoint into a compatible model and return its path."""
    path = resolve_model_checkpoint(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint {path} does not contain a state dictionary")

    adapter_checkpoint = "metadata" in payload or "state_dict" in payload
    if adapter_checkpoint:
        metadata = payload.get("metadata")
        state_dict = payload.get("state_dict")
        if not isinstance(metadata, Mapping) or not isinstance(state_dict, dict):
            raise TypeError(f"Adapter checkpoint {path} has an invalid envelope")
        current_metadata = getattr(model, "checkpoint_metadata", None)
        current_state = getattr(model, "checkpoint_state_dict", None)
        if not callable(current_metadata) or not callable(current_state):
            raise ValueError(
                f"Adapter checkpoint {path} requires a compatible adapter model"
            )
        expected_metadata = current_metadata()
        comparison_metadata = dict(metadata)
        if (
            comparison_metadata.get("checkpoint_type")
            == "profile_encoder_decoder_adapter"
            and "decoder_is_causal" not in comparison_metadata
        ):
            # Profile adapters written before this setting existed always used
            # bidirectional decoder attention.
            comparison_metadata["decoder_is_causal"] = False
        mismatches = {
            key: (comparison_metadata.get(key), expected_metadata.get(key))
            for key in expected_metadata
            if comparison_metadata.get(key) != expected_metadata.get(key)
        }
        if mismatches:
            raise ValueError(
                f"Adapter checkpoint metadata does not match the selected model: "
                f"{mismatches}"
            )
        expected_keys = set(current_state())
        actual_keys = set(state_dict)
        if actual_keys != expected_keys:
            raise ValueError(
                "Adapter checkpoint keys do not match the selected model; "
                f"missing={sorted(expected_keys - actual_keys)}, "
                f"unexpected={sorted(actual_keys - expected_keys)}"
            )
    else:
        state_dict = payload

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
