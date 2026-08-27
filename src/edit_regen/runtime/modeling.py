"""Runtime tensor transfer and model-state preparation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def move_to_device(data: Any, device, dtype=None) -> Any:
    """Recursively move tensors while preserving container types."""
    if isinstance(data, Mapping):
        return type(data)(
            {key: move_to_device(value, device, dtype) for key, value in data.items()}
        )
    if isinstance(data, tuple):
        return tuple(move_to_device(value, device, dtype) for value in data)
    if isinstance(data, list):
        return [move_to_device(value, device, dtype) for value in data]
    if isinstance(data, torch.Tensor):
        if dtype is not None:
            data = data.to(dtype=dtype)
        return data.to(device)
    return data


def prepare_model_for_inference(model):
    """Disable checkpointing, enable caching, and enter evaluation mode."""
    try:
        model.gradient_checkpointing_disable()
    except (AttributeError, NotImplementedError):
        pass
    model.eval()
    model.config.use_cache = True
    return model
