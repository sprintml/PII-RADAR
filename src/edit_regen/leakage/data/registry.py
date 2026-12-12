"""Dataset task registry of the leakage pipeline: ``config/leakage/datasets/*.yaml``.

Replaces the source's ``src.moka.dataset.datasets`` (a dict filled from
``config/datasets/*.yaml`` at import time). Each YAML file maps task names to
``{_target_: <dotted class path>, **kwargs}``; per treatment ``<t>`` the tasks are
``long_stories_<t>_members``, ``long_stories_<t>_non_members`` and ``long_stories_<t>_ref``.

    from src.edit_regen.leakage.data.registry import instantiate_dataset
    dataset = instantiate_dataset("long_stories_scenario0_ref", args=data_args, tokenizer=tok)
"""

from __future__ import annotations

import copy
import importlib
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from ..paths import DATASET_CONFIG_DIR, REPO_ROOT

_TARGET_PREFIX = "src.edit_regen.leakage."


def _iter_yaml_files(config_dir: Path | str) -> Iterator[tuple[Path, Any]]:
    """``(path, loaded YAML)`` of every ``config_dir/*.yaml``, in sorted order."""
    for path in sorted(Path(config_dir).glob("*.yaml")):
        with path.open("r", encoding="utf-8") as handle:
            yield path, yaml.safe_load(handle)


def load_dataset_registry(config_dir: Path | str = REPO_ROOT / DATASET_CONFIG_DIR) -> dict[str, dict[str, Any]]:
    """Every task of ``config_dir/*.yaml`` (files in sorted order); a task defined twice is an error."""
    tasks: dict[str, dict[str, Any]] = {}
    origins: dict[str, Path] = {}
    found = False
    for path, loaded in _iter_yaml_files(config_dir):
        found = True
        if loaded is None:
            continue
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected a YAML mapping in {path}")
        for name, config in loaded.items():
            name = str(name)
            if name in tasks:
                raise ValueError(f"Dataset task {name!r} defined in both {origins[name]} and {path}")
            if not isinstance(config, Mapping) or not isinstance(config.get("_target_"), str):
                raise ValueError(f"Dataset task {name!r} in {path} needs a mapping with a _target_")
            tasks[name] = dict(config)
            origins[name] = path
    if not found:
        raise FileNotFoundError(f"No dataset configs in {config_dir}")
    return tasks


def load_dataset_configs(config_dir: Path | str) -> dict[str, Any]:
    """Every entry of ``config_dir/*.yaml`` merged as read (a later file wins), without validating them.

    The analysis only reads names and ``metadata_paths`` from the registry, so it
    does not need the entries to be instantiable.
    """
    configs: dict[str, Any] = {}
    for _, loaded in _iter_yaml_files(config_dir):
        if isinstance(loaded, dict):
            configs.update(loaded)
    return configs


@cache
def dataset_registry() -> dict[str, dict[str, Any]]:
    """The repository's registry, read on first use so that importing the package touches no file.

    Shared: copy an entry before modifying it.
    """
    return load_dataset_registry()


def resolve_target(target: str):
    """The class a task's ``_target_`` names; only ``src.edit_regen.leakage.*`` targets are accepted."""
    if not isinstance(target, str) or not target.startswith(_TARGET_PREFIX):
        raise ValueError(f"Dataset _target_ must start with {_TARGET_PREFIX!r}; got {target!r}")
    module_name, _, attribute = target.rpartition(".")
    resolved = getattr(importlib.import_module(module_name), attribute, None)
    if resolved is None or not callable(resolved):
        raise ImportError(f"Dataset target not found or not callable: {target}")
    return resolved


def instantiate_dataset(task: str, *, args: Any, tokenizer=None, max_length: int | None = None):
    """Build task ``task`` from its YAML kwargs plus ``args``/``tokenizer``/``max_length``.

    Equivalent to the source's ``instantiate(datasets[task], _partial_=True)(args=..., tokenizer=..., max_length=...)``.
    """
    registry = dataset_registry()
    if task not in registry:
        raise KeyError(f"Unknown dataset task {task!r}")
    config = copy.deepcopy(registry[task])
    target = config.pop("_target_")
    return resolve_target(target)(args=args, tokenizer=tokenizer, max_length=max_length, **config)
