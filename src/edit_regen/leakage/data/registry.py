"""Dataset task registry of the leakage pipeline: ``config/leakage/datasets/*.yaml``.

Replaces the source's ``src.moka.dataset.datasets`` (a dict filled from
``config/datasets/*.yaml`` at import time). Each YAML file maps task names to
``{_target_: <dotted class path>, **kwargs}``; per treatment ``<t>`` the tasks are
``long_stories_<t>_members``, ``long_stories_<t>_non_members`` and ``long_stories_<t>_ref``.

    from src.edit_regen.leakage.data.registry import datasets, instantiate_dataset
    config = datasets["long_stories_scenario0_ref"]          # plain dict, a fresh copy
    dataset = instantiate_dataset("long_stories_scenario0_ref", args=data_args, tokenizer=tok)
"""

from __future__ import annotations

import copy
import importlib
from collections.abc import Mapping
from pathlib import Path
from threading import RLock
from typing import Any

import yaml

from ..paths import CONFIG_ROOT
from .text_document import REPO_ROOT

DATASET_CONFIG_DIR = REPO_ROOT / CONFIG_ROOT / "datasets"
_TARGET_PREFIX = "src.edit_regen.leakage."


def load_dataset_registry(config_dir: Path | str = DATASET_CONFIG_DIR) -> dict[str, dict[str, Any]]:
    """Every task of ``config_dir/*.yaml`` (files in sorted order); a task defined twice is an error."""
    tasks: dict[str, dict[str, Any]] = {}
    origins: dict[str, Path] = {}
    paths = sorted(Path(config_dir).glob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"No dataset configs in {config_dir}")
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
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
    return tasks


class _LazyRegistry(Mapping[str, dict[str, Any]]):
    """``load_dataset_registry()`` read on first access, so importing the package touches no file."""

    def __init__(self, config_dir: Path | str = DATASET_CONFIG_DIR) -> None:
        self.config_dir = Path(config_dir)
        self._tasks: dict[str, dict[str, Any]] | None = None
        self._lock = RLock()

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._tasks is None:
            with self._lock:
                if self._tasks is None:
                    self._tasks = load_dataset_registry(self.config_dir)
        return self._tasks

    def __getitem__(self, name: str) -> dict[str, Any]:
        return copy.deepcopy(self._load()[name])

    def __iter__(self):
        return iter(self._load())

    def __len__(self) -> int:
        return len(self._load())


datasets: Mapping[str, dict[str, Any]] = _LazyRegistry()
"""Task name -> config, as the source's ``src.moka.dataset.datasets``."""


def resolve_target(target: str):
    """The class a task's ``_target_`` names; only ``src.edit_regen.leakage.*`` targets are accepted."""
    if not isinstance(target, str) or not target.startswith(_TARGET_PREFIX):
        raise ValueError(f"Dataset _target_ must start with {_TARGET_PREFIX!r}; got {target!r}")
    module_name, _, attribute = target.rpartition(".")
    resolved = getattr(importlib.import_module(module_name), attribute, None)
    if resolved is None or not callable(resolved):
        raise ImportError(f"Dataset target not found or not callable: {target}")
    return resolved


def instantiate_dataset(
    task: str,
    *,
    args: Any,
    tokenizer=None,
    max_length: int | None = None,
    registry: Mapping[str, Mapping[str, Any]] | None = None,
    **overrides: Any,
):
    """Build task ``task``: its YAML kwargs, then ``overrides``, plus ``args``/``tokenizer``/``max_length``.

    Equivalent to the source's ``instantiate(datasets[task], _partial_=True)(args=..., tokenizer=..., max_length=...)``.
    """
    registry = datasets if registry is None else registry
    if task not in registry:
        raise KeyError(f"Unknown dataset task {task!r}")
    config = copy.deepcopy(dict(registry[task]))
    target = config.pop("_target_")
    config.update(overrides)
    return resolve_target(target)(args=args, tokenizer=tokenizer, max_length=max_length, **config)
