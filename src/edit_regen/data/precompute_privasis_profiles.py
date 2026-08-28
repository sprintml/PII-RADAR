"""Command-line entrypoint for precomputing Privasis profile token caches."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import hydra
from omegaconf import DictConfig, OmegaConf

from src.edit_regen.models.regen import RegenTokenizer

from .factory import task_names
from .privasis_profiles import build_privasis_profile_cache
from .registry import TASKS


def _resolve_config(config: DictConfig) -> SimpleNamespace:
    configured_tasks = OmegaConf.to_container(config.dataset.tasks, resolve=True)
    names = task_names(SimpleNamespace(tasks=configured_tasks))
    if len(names) != 1:
        raise ValueError("Profile cache preprocessing requires exactly one task")
    task_name = names[0]
    dataset_config = TASKS.get(task_name)
    if not isinstance(dataset_config, dict):
        raise KeyError(f"Dataset task {task_name!r} was not found")
    if not dataset_config.get("cache_path"):
        raise ValueError(f"Dataset task {task_name!r} is missing cache_path")
    model_name_or_path = OmegaConf.select(config, "backbone.model_name_or_path")
    llm_name = OmegaConf.select(config, "architecture.llm_name")
    if not model_name_or_path:
        raise ValueError("backbone.model_name_or_path must be configured")
    if not llm_name:
        raise ValueError("architecture.llm_name must be configured")
    return SimpleNamespace(
        model_name_or_path=str(model_name_or_path),
        llm_name=str(llm_name),
        tokenizer_cache_dir=OmegaConf.select(config, "recipe.cache_dir"),
        profile_cache_path=dataset_config["cache_path"],
    )


def precompute(config: DictConfig) -> None:
    """Build both profile splits selected by the composed experiment."""
    resolved = _resolve_config(config)
    options = config.precompute_profiles
    if not resolved.model_name_or_path or not str(resolved.llm_name).startswith(
        "regen_"
    ):
        raise ValueError("The selected config is not a ReGen Qwen config")
    if Path(resolved.profile_cache_path).exists() and not options.force:
        raise FileExistsError(
            f"Cache path already exists: {resolved.profile_cache_path}. "
            "Pass --force to rebuild it."
        )

    tokenizer = RegenTokenizer.from_pretrained(
        resolved.model_name_or_path,
        padding_side="left",
        use_fast=True,
        cache_dir=resolved.tokenizer_cache_dir,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    available_cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    workers = (
        int(options.workers)
        if options.workers is not None
        else min(32, available_cpus)
    )
    print(
        f"Building {resolved.profile_cache_path} with {workers} worker(s), "
        f"map batch size {options.map_batch_size}"
    )
    manifest = build_privasis_profile_cache(
        tokenizer=tokenizer,
        cache_path=resolved.profile_cache_path,
        split_seed=int(options.split_seed),
        validation_fraction=float(options.validation_fraction),
        workers=workers,
        map_batch_size=int(options.map_batch_size),
        force=bool(options.force),
        build_command=(
            "python -m src.edit_regen.data.precompute_privasis_profiles"
        ),
    )
    print(
        "Cached "
        f"{manifest['splits']['train']['record_count']} train and "
        f"{manifest['splits']['validation']['record_count']} validation profiles "
        f"at {resolved.profile_cache_path}"
    )


@hydra.main(
    version_base="1.3",
    config_path="../../../config/run",
    config_name="precompute_privasis_profiles",
)
def main(config: DictConfig) -> None:
    precompute(config)


if __name__ == "__main__":
    main()
