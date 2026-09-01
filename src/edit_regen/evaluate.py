"""Evaluate a Hydra-configured ReGen experiment."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.edit_regen.config import experiment_name
from src.edit_regen.evaluation.regen import (
    _output_path,
    _print_results,
    evaluate_configured_regen,
)


def evaluate(config: DictConfig) -> Path:
    """Evaluate one composed experiment and persist its metrics."""
    options = config.evaluation
    dataset_task = (
        str(options.dataset_task) if options.dataset_task is not None else None
    )
    checkpoint = (
        str(options.target_ckpt_path)
        if options.target_ckpt_path is not None
        else None
    )
    cache_path = options.get("cache_path")
    source_cache_path = options.get("source_cache_path")
    result = evaluate_configured_regen(
        config=config,
        dataset_task=dataset_task,
        target_ckpt_path=checkpoint,
        cache_path=str(cache_path) if cache_path is not None else None,
        source_cache_path=(
            str(source_cache_path) if source_cache_path is not None else None
        ),
        seed=int(options.seed),
        batch_size=int(options.batch_size),
        dataloader_num_workers=int(options.dataloader_num_workers),
        copy_threshold=float(options.copy_threshold),
        num_samples=(
            int(options.num_samples) if options.num_samples is not None else None
        ),
        matched_shuffled_conditioning=bool(
            options.get("matched_shuffled_conditioning", False)
        ),
        matched_shuffled_seed=int(options.get("matched_shuffled_seed", 21337)),
    )
    _print_results(result)
    output_path = _output_path(
        str(options.output_dir),
        experiment_name(config),
        result["checkpoint_path"],
        dataset_task,
        profile_conditioned=result["evaluator"] == "profile_conditioned_regen",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(f"Saved evaluation results to {output_path}")
    return output_path


@hydra.main(
    version_base="1.3", config_path="../../config/run", config_name="evaluate"
)
def main(config: DictConfig) -> None:
    evaluate(config)


if __name__ == "__main__":
    main()
