"""Command-line entrypoint for precomputing Privasis profile token caches."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import hydra
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from ..factory import resolve_single_task
from ..profiles.reconstruction import build_privasis_profile_cache


_CONFIG_PATH = str(Path(__file__).resolve().parents[4] / "config" / "run")


def _resolve_config(config: DictConfig) -> SimpleNamespace:
    configured_tasks = OmegaConf.to_container(config.dataset.tasks, resolve=True)
    task = resolve_single_task(
        SimpleNamespace(tasks=configured_tasks),
        required=("cache_path",),
        purpose="Profile cache preprocessing",
    )
    dataset_config = task.config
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
    if resolved.llm_name != "profile_encoding_qwen3":
        raise ValueError("The selected config is not a profile-encoding config")
    if Path(resolved.profile_cache_path).exists() and not options.force:
        raise FileExistsError(
            f"Cache path already exists: {resolved.profile_cache_path}. "
            "Pass --force to rebuild it."
        )

    tokenizer = AutoTokenizer.from_pretrained(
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
            "python -m src.edit_regen.data.commands.precompute_privasis_profiles"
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
    config_path=_CONFIG_PATH,
    config_name="dataset/privasis_profiles/precompute",
)
def main(config: DictConfig) -> None:
    precompute(config)


if __name__ == "__main__":
    main()
