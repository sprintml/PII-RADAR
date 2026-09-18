"""Canonical serialization for trained Edit ReGen model state."""

from __future__ import annotations

import os
import hashlib
from collections.abc import Mapping
from pathlib import Path

import torch

MODEL_CHECKPOINT_FILENAME = "model.pth"
REGEN_CHECKPOINT_TYPES = frozenset(
    {"non_conditioned_regen", "text_profile_conditioned_regen"}
)


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 of one local artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Hash names, dtypes, shapes, and exact tensor bytes deterministically."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()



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


def load_checkpoint_metadata(checkpoint_path: str | Path) -> dict[str, object]:
    """Return an adapter checkpoint's metadata without reading its tensors."""
    path = resolve_model_checkpoint(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    metadata = payload.get("metadata") if isinstance(payload, dict) else None
    return dict(metadata) if isinstance(metadata, Mapping) else {}


def save_model_checkpoint(model, output_dir: str | Path) -> Path:
    """Atomically save a full model or an adapter-aware checkpoint."""
    destination = Path(output_dir) / MODEL_CHECKPOINT_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f"{destination.suffix}.tmp")
    checkpoint_state = getattr(model, "checkpoint_state_dict", None)
    checkpoint_metadata = getattr(model, "checkpoint_metadata", None)
    if callable(checkpoint_state) and callable(checkpoint_metadata):
        state_dict = checkpoint_state()
        metadata = dict(checkpoint_metadata())
        if metadata.get("checkpoint_type") in REGEN_CHECKPOINT_TYPES:
            metadata["state_dict_sha256"] = state_dict_sha256(state_dict)
        payload = {
            "metadata": metadata,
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
        prepare = getattr(model, "prepare_checkpoint_load", None)
        if callable(prepare):
            prepare(metadata)
        current_metadata = getattr(model, "checkpoint_metadata", None)
        current_state = getattr(model, "checkpoint_state_dict", None)
        if not callable(current_metadata) or not callable(current_state):
            raise ValueError(
                f"Adapter checkpoint {path} requires a compatible adapter model"
            )
        expected_metadata = dict(current_metadata())
        comparison_metadata = dict(metadata)
        version = comparison_metadata.get("format_version")
        checkpoint_type = comparison_metadata.get("checkpoint_type")
        if checkpoint_type in REGEN_CHECKPOINT_TYPES and version == 1:
            # The two ReGens share one envelope; checkpoint_type is an
            # identity key, so neither restores into the other.
            actual_hash = state_dict_sha256(state_dict)
            if comparison_metadata.get("state_dict_sha256") != actual_hash:
                raise ValueError("ReGen checkpoint hash is invalid")
            excluded = {
                "initialization_ancestry",
                "trainable_components",
                "state_dict_sha256",
            }
            if (
                comparison_metadata.get("decoder_state")
                == expected_metadata.get("decoder_state")
                == "merged_full"
            ):
                # A dense decoder carries no adapters: whether LoRA was
                # injected and folded before full_decoder training (as
                # older builds did) or never created is provenance, not
                # identity, once every weight is dense.
                excluded.add("lora_topology")
            identity_keys = tuple(
                key for key in expected_metadata if key not in excluded
            )
        else:
            identity_keys = tuple(expected_metadata)
        mismatches = {
            key: (comparison_metadata.get(key), expected_metadata.get(key))
            for key in identity_keys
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


