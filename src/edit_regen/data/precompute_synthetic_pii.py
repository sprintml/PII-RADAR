"""Command-line entrypoint for precomputing synthetic PII token caches."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoConfig, PreTrainedTokenizer

from src.edit_regen.regen_tokenizer import RegenTokenizer
from src.edit_regen.text_config import resolve_named_config

from .registry import DATASETS

from .synthetic_pii_cache import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_PROFILE_BATCH_SIZE,
    build_cache,
)


def _effective_max_length(
    tokenizer: PreTrainedTokenizer,
    model_config: Any,
    requested: int | None,
) -> int:
    candidates = []
    for value in (
        getattr(model_config, "max_position_embeddings", None),
        getattr(tokenizer, "model_max_length", None),
    ):
        if isinstance(value, int) and 0 < value < 1_000_000:
            candidates.append(value)
    candidates.append(DEFAULT_MAX_LENGTH if requested is None else int(requested))
    return min(candidates)


def _resolve_config(method: str, config_name: str) -> SimpleNamespace:
    config = resolve_named_config(method, config_name)
    model_args = config.get("model_args", {})
    data_args = config.get("data_args", {})
    training_args = config.get("training_args", {})
    task_names = [
        task.strip()
        for task in str(data_args.get("tasks", "")).split(",")
        if task.strip()
    ]
    if len(task_names) != 1:
        raise ValueError("ReGen cache preprocessing requires exactly one dataset task")
    task_name = task_names[0]
    dataset_config = DATASETS.get(task_name)
    if not isinstance(dataset_config, dict):
        raise KeyError(f"Dataset task {task_name!r} was not found")

    required = ("stories_path", "profiles_path", "cache_path")
    missing = [key for key in required if not dataset_config.get(key)]
    if missing:
        raise ValueError(f"Dataset task {task_name!r} is missing {missing}")
    return SimpleNamespace(
        model_name_or_path=model_args.get("model_name_or_path"),
        llm_name=model_args.get("llm_name"),
        requested_max_length=training_args.get("model_max_length", DEFAULT_MAX_LENGTH),
        cache_dir=training_args.get("cache_dir"),
        stories_path=dataset_config["stories_path"],
        profiles_path=dataset_config["profiles_path"],
        cache_path=dataset_config["cache_path"],
        seed=int(dataset_config.get("seed", 123)),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--profile-batch-size", type=int, default=DEFAULT_PROFILE_BATCH_SIZE
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    resolved = _resolve_config(args.method, args.config)
    if not resolved.model_name_or_path or not str(resolved.llm_name).startswith(
        "regen_"
    ):
        raise ValueError("The selected config is not a ReGen model config")
    if Path(resolved.cache_path).exists() and not args.force:
        raise FileExistsError(
            f"Cache path already exists: {resolved.cache_path}. "
            "Pass --force to rebuild it."
        )

    tokenizer = RegenTokenizer.from_pretrained(
        resolved.model_name_or_path,
        padding_side="left",
        use_fast=True,
        cache_dir=resolved.cache_dir,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model_config = AutoConfig.from_pretrained(
        resolved.model_name_or_path,
        cache_dir=resolved.cache_dir,
    )
    max_length = _effective_max_length(
        tokenizer,
        model_config,
        requested=resolved.requested_max_length,
    )
    available_cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    workers = args.workers if args.workers is not None else min(8, available_cpus)
    build_command = (
        "bash bash_scripts/regen/precompute.bash " f"{args.method} {args.config}"
    )
    print(
        f"Building {resolved.cache_path} with {workers} worker(s), "
        f"profile batch size {args.profile_batch_size}, max length {max_length}"
    )
    manifest = build_cache(
        tokenizer=tokenizer,
        stories_path=resolved.stories_path,
        profiles_path=resolved.profiles_path,
        cache_path=resolved.cache_path,
        seed=resolved.seed,
        max_length=max_length,
        profile_batch_size=args.profile_batch_size,
        workers=workers,
        force=args.force,
        build_command=build_command,
    )
    print(
        f"Cached {manifest['record_count']} records at {resolved.cache_path} "
        f"for tokenizer {manifest['tokenizer_fingerprint'][:12]}"
    )


if __name__ == "__main__":
    main()
