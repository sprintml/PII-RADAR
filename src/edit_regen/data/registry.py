"""Dataset task catalog and safe target construction."""

from __future__ import annotations

import copy
import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import yaml

from src.edit_regen.config.arguments import PROJECT_ROOT

TASK_CONFIG_DIR = PROJECT_ROOT / "config" / "tasks"
_TARGET_PREFIX = "src.edit_regen."


@dataclass(frozen=True)
class TaskCatalog(Mapping[str, dict[str, Any]]):
    """Validated, read-only task definitions loaded from YAML files."""

    _tasks: dict[str, dict[str, Any]]
    _origins: dict[str, Path]

    @classmethod
    def from_directory(cls, config_dir: Path = TASK_CONFIG_DIR) -> "TaskCatalog":
        tasks: dict[str, dict[str, Any]] = {}
        origins: dict[str, Path] = {}
        for path in sorted(Path(config_dir).glob("*.yaml")):
            with path.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle)
            if not isinstance(loaded, Mapping):
                raise ValueError(f"Expected a YAML mapping in {path}")
            for task_name, task_config in loaded.items():
                name = str(task_name)
                if name in tasks:
                    raise ValueError(
                        f"Duplicate dataset task {name!r} in {origins[name]} and {path}"
                    )
                if not isinstance(task_config, Mapping):
                    raise ValueError(f"Dataset task {name!r} must be a mapping")
                config = copy.deepcopy(dict(task_config))
                target = config.get("_target_")
                if not isinstance(target, str) or not target:
                    raise ValueError(f"Dataset task {name!r} has no _target_")
                tasks[name] = config
                origins[name] = path
        return cls(tasks, origins)

    def __getitem__(self, name: str) -> dict[str, Any]:
        return copy.deepcopy(self._tasks[name])

    def __iter__(self):
        return iter(self._tasks)

    def __len__(self) -> int:
        return len(self._tasks)

    def origin(self, name: str) -> Path:
        return self._origins[name]

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(self._tasks)


class LazyTaskCatalog(Mapping[str, dict[str, Any]]):
    """Compatibility mapping that avoids filesystem I/O during package import."""

    def __init__(self, config_dir: Path = TASK_CONFIG_DIR) -> None:
        self.config_dir = Path(config_dir)
        self._catalog: TaskCatalog | None = None
        self._lock = RLock()

    def load(self) -> TaskCatalog:
        if self._catalog is None:
            with self._lock:
                if self._catalog is None:
                    self._catalog = TaskCatalog.from_directory(self.config_dir)
        return self._catalog

    def __getitem__(self, name: str) -> dict[str, Any]:
        return self.load()[name]

    def __iter__(self):
        return iter(self.load())

    def __len__(self) -> int:
        return len(self.load())


def load_task_catalog(
    config_dir: Path = TASK_CONFIG_DIR,
) -> dict[str, dict[str, Any]]:
    """Compatibility loader returning a defensive plain mapping."""
    return TaskCatalog.from_directory(config_dir).as_dict()


def resolve_target(target: str):
    """Resolve a project-owned dotted class path without Hydra."""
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
    num_samples: int | None = None,
    registry: Mapping[str, Mapping[str, Any]] | None = None,
    profile_prefix: bool = False,
    prefix_profiles: int = 1,
):
    """Instantiate one configured task.

    How many rows a task reads is part of what the task *is* -- a named slice
    of a cache, like `template_profile_multilingual_300k_train` -- so the count
    lives on the task entry and there is no run-level knob that rewrites it. A
    caller that is sizing a cohort rather than naming a corpus passes
    ``num_samples`` here: that is the held-out split under
    ``data.eval_num_samples`` and the evaluation entry points, never training.

    ``profile_prefix`` asks a conditioned benchmark to prepend the drawn profile
    to the document in decoder tokens (the text-conditioned ReGen's layout);
    ``prefix_profiles`` asks it for that many profiles, one per line.
    """
    registry = TASKS if registry is None else registry
    if task_name not in registry:
        raise KeyError(f"Unknown dataset task {task_name!r}")
    config = copy.deepcopy(dict(registry[task_name]))
    try:
        target = config.pop("_target_")
    except KeyError as error:
        raise ValueError(f"Dataset task {task_name!r} has no _target_") from error

    if num_samples is not None:
        config["num_samples"] = int(num_samples)
    if tokenizer is not None:
        config["tokenizer"] = tokenizer
    if profile_prefix:
        config["profile_prefix"] = True
        if int(prefix_profiles) != 1:
            config["prefix_profiles"] = int(prefix_profiles)
    return resolve_target(target)(args=args, **config)

TASKS: Mapping[str, dict[str, Any]] = LazyTaskCatalog()
