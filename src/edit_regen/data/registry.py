"""Onion-owned dataset registry and safe target construction."""

from __future__ import annotations

import copy
import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from src.edit_regen.text_config import PROJECT_ROOT

DATASET_CONFIG_DIR = PROJECT_ROOT / "config" / "datasets"
_TARGET_PREFIX = "src.edit_regen."


def load_dataset_registry(
    config_dir: Path = DATASET_CONFIG_DIR,
) -> dict[str, dict[str, Any]]:
    """Load all task mappings and fail if any name is declared twice."""
    registry: dict[str, dict[str, Any]] = {}
    origins: dict[str, Path] = {}
    for path in sorted(config_dir.glob("*.yaml")):
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected a YAML mapping in {path}")
        for task_name, task_config in loaded.items():
            if task_name in registry:
                raise ValueError(
                    f"Duplicate dataset task {task_name!r} in {origins[task_name]} "
                    f"and {path}"
                )
            if not isinstance(task_config, Mapping):
                raise ValueError(f"Dataset task {task_name!r} must be a mapping")
            registry[str(task_name)] = copy.deepcopy(dict(task_config))
            origins[str(task_name)] = path
    return registry


def resolve_target(target: str):
    """Resolve an Onion-owned dotted class path without Hydra."""
    if not isinstance(target, str) or not target.startswith(_TARGET_PREFIX):
        raise ValueError(
            f"Dataset _target_ must start with {_TARGET_PREFIX!r}; got {target!r}"
        )
    module_name, separator, attribute = target.rpartition(".")
    if not separator or not attribute:
        raise ValueError(f"Invalid dataset _target_: {target!r}")
    module = importlib.import_module(module_name)
    try:
        resolved = getattr(module, attribute)
    except AttributeError as error:
        raise ImportError(f"Dataset target not found: {target}") from error
    if not callable(resolved):
        raise TypeError(f"Dataset target is not callable: {target}")
    return resolved


def instantiate_task(
    task_name: str,
    *,
    args,
    tokenizer=None,
    max_length: int | None = None,
    num_samples: int | None = None,
    registry: Mapping[str, Mapping[str, Any]] | None = None,
):
    """Instantiate one configured task with explicit sample-count precedence."""
    registry = DATASETS if registry is None else registry
    if task_name not in registry:
        raise KeyError(f"Unknown dataset task {task_name!r}")
    config = copy.deepcopy(dict(registry[task_name]))
    try:
        target = config.pop("_target_")
    except KeyError as error:
        raise ValueError(f"Dataset task {task_name!r} has no _target_") from error

    global_num_samples = getattr(args, "num_samples", None)
    if num_samples is not None:
        config["num_samples"] = int(num_samples)
    elif global_num_samples is not None:
        config["num_samples"] = int(global_num_samples)
    if tokenizer is not None:
        config["tokenizer"] = tokenizer
    if max_length is not None:
        config["max_length"] = int(max_length)
    return resolve_target(target)(args=args, **config)


DATASETS = load_dataset_registry()
