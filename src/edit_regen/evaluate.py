"""Evaluate a Hydra-configured ReGen experiment."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.edit_regen.config import experiment_name, with_run_model_config
from src.edit_regen.evaluation.ddim import (
    evaluate_configured_profile_ddim,
    shard_path,
)
from src.edit_regen.evaluation.regen import (
    _output_path,
    _print_results,
    evaluate_configured_regen,
)
from src.edit_regen.evaluation.regen.detection import evaluate_detection_phase

_DETECTION_PHASES = ("gate", "paired", "detection")


def _evaluate_profile_lm(config: DictConfig, options, *, checkpoint: str | None) -> Path:
    """Sample a trained profile LM, score the cohort, and persist its metrics."""
    from src.edit_regen.evaluation.profile_lm import evaluate_configured_profile_lm

    settings = options.get("profile_lm") or {}

    def setting(name: str, default):
        value = settings.get(name, default)
        return default if value is None else value

    inventories = setting("format_inventories", None)
    result = evaluate_configured_profile_lm(
        config=config,
        target_ckpt_path=checkpoint,
        seed=int(options.seed),
        num_samples=int(setting("num_samples", 50000)),
        batch_size=int(setting("batch_size", 256)),
        reference_profiles=int(setting("reference_profiles", 100000)),
        max_new_tokens=int(setting("max_new_tokens", 384)),
        temperature=float(setting("temperature", 1.0)),
        top_p=float(setting("top_p", 1.0)),
        top_k=int(setting("top_k", 0)),
        shard_index=int(setting("shard_index", 0)),
        shard_count=int(setting("shard_count", 1)),
        format_inventories=(
            [str(path) for path in inventories] if inventories else None
        ),
        samples_path=(
            str(settings["samples_path"])
            if settings.get("samples_path") is not None
            else None
        ),
        reference_cohort_path=(
            str(settings["reference_cohort_path"])
            if settings.get("reference_cohort_path") is not None
            else None
        ),
    )
    validity = result["generation"]["validity"]
    collisions = result["generation"]["collisions"]
    print(
        " ".join(
            (
                f"samples={result['sample_count']}",
                "unordered_strict_valid="
                f"{validity['unordered_strict_generation_valid']['rate']:.6f}",
                f"ordered_keys={validity['ordered_keys']['rate']:.6f}",
                "exact_collision="
                f"{collisions['exact_full_profile_rate']:.6f}",
                f"near_collision={collisions['near_collision_rate']:.6f}",
            )
        )
    )
    if result.get("samples_path"):
        print(f"Wrote {result['samples_written']:,} generations to {result['samples_path']}")
    output_path = shard_path(
        Path(str(options.output_dir))
        / Path(result["checkpoint_path"]).parent.name
        / "profile_lm_generation_metrics.json",
        int(result["protocol"]["shard_index"]),
        int(result["protocol"]["shard_count"]),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(f"Saved evaluation results to {output_path}")
    return output_path


def evaluate(config: DictConfig) -> Path:
    """Evaluate one composed experiment and persist its metrics."""
    # The preset decides what to score; the run being scored decides what the
    # model is, so every model.* section comes from the resolved config saved
    # beside its checkpoint rather than from the preset's defaults.
    config = with_run_model_config(config)
    options = config.evaluation
    phase = str(options.get("phase", "regen"))
    if phase not in ("regen", *_DETECTION_PHASES):
        raise ValueError(
            f"Unknown evaluation.phase {phase!r}; expected 'regen', "
            + ", ".join(repr(name) for name in _DETECTION_PHASES)
        )
    if phase in _DETECTION_PHASES:
        written = evaluate_detection_phase(
            config,
            phase=phase,
            output_dir=str(options.output_dir),
            target_ckpt_path=(
                str(options.target_ckpt_path)
                if options.target_ckpt_path is not None
                else None
            ),
            dataset_task=(
                str(options.dataset_task)
                if options.dataset_task is not None
                else None
            ),
            tasks=(
                [str(task) for task in options.tasks]
                if options.get("tasks") is not None
                else None
            ),
            thresholds=[float(value) for value in options.get("thresholds", [0.5])],
            selection_json=(
                str(options.selection_json)
                if options.get("selection_json") is not None
                else None
            ),
            num_samples=(
                int(options.num_samples)
                if options.num_samples is not None
                else None
            ),
            batch_size=int(options.batch_size),
            seed=int(options.seed),
            paired_cache=(
                str(options.paired_cache)
                if options.get("paired_cache") is not None
                else None
            ),
            paired_num_samples=(
                int(options.paired_num_samples)
                if options.get("paired_num_samples") is not None
                else None
            ),
            allow_untrained_initialization=bool(
                options.get("allow_untrained_initialization", False)
            ),
            artifact_checkpoint_sha256=bool(
                options.get("artifact_checkpoint_sha256", True)
            ),
        )
        for path in written:
            print(f"Saved {phase} evaluation results to {path}")
        return written[-1]
    dataset_task = (
        str(options.dataset_task) if options.dataset_task is not None else None
    )
    checkpoint = (
        str(options.target_ckpt_path)
        if options.target_ckpt_path is not None
        else None
    )
    num_samples = (
        int(options.num_samples) if options.num_samples is not None else None
    )
    artifact_dir = options.get("artifact_dir")
    if str(config.model.architecture.llm_name).startswith("profile_lm_"):
        if dataset_task is not None:
            raise ValueError(
                "Profile-LM evaluation samples from the model's own prior; "
                "evaluation.dataset_task does not apply"
            )
        return _evaluate_profile_lm(config, options, checkpoint=checkpoint)
    if str(config.model.architecture.llm_name) == "vae_profile_ddim":
        if dataset_task is not None:
            raise ValueError(
                "Profile-DDIM evaluation uses its configured held-out pair task; "
                "evaluation.dataset_task does not apply"
            )
        result = evaluate_configured_profile_ddim(
            config=config,
            target_ckpt_path=checkpoint,
            seed=int(options.seed),
            batch_size=int(options.batch_size),
            dataloader_num_workers=int(options.dataloader_num_workers),
            num_samples=num_samples,
            sampling_steps=(
                int(options.ddim_sampling_steps)
                if options.get("ddim_sampling_steps") is not None
                else None
            ),
            example_count=int(options.get("example_count", 6)),
            samples_path=(
                str(options.ddim_samples_path)
                if options.get("ddim_samples_path") is not None
                else None
            ),
            shard_index=int(options.get("ddim_shard_index", 0)),
            shard_count=int(options.get("ddim_shard_count", 1)),
        )
    else:
        if dataset_task is None:
            raise ValueError(
                "ReGen evaluation needs evaluation.dataset_task naming a task "
                "from config/tasks/regen_eval.yaml"
            )
        result = evaluate_configured_regen(
            config=config,
            dataset_task=dataset_task,
            target_ckpt_path=checkpoint,
            seed=int(options.seed),
            batch_size=int(options.batch_size),
            dataloader_num_workers=int(options.dataloader_num_workers),
            copy_threshold=float(options.copy_threshold),
            num_samples=num_samples,
            matched_shuffled_conditioning=bool(
                options.get("matched_shuffled_conditioning", False)
            ),
            matched_shuffled_seed=int(options.get("matched_shuffled_seed", 21337)),
            artifact_dir=str(artifact_dir) if artifact_dir is not None else None,
            artifact_checkpoint_sha256=bool(
                options.get("artifact_checkpoint_sha256", True)
            ),
            allow_untrained_initialization=bool(
                options.get("allow_untrained_initialization", False)
            ),
        )
    if result["evaluator"] == "vae_profile_ddim":
        generated = result["generation"]
        print(
            " ".join(
                (
                    f"samples={generated['profiles']}",
                    "parse_valid="
                    f"{generated['validity']['parse_valid']['rate']:.6f}",
                    "strict_valid="
                    f"{generated['validity']['strict_generation_valid']['rate']:.6f}",
                    "layout_match="
                    f"{result['conditioning_adherence']['exact_ordered_layout_match_rate']:.6f}",
                    "swd="
                    f"{result['representations']['sliced_wasserstein_128']:.6f}",
                )
            )
        )
        output_path = shard_path(
            Path(str(options.output_dir))
            / Path(result["checkpoint_path"]).parent.name
            / "heldout_profile_ddim_metrics.json",
            int(result["protocol"]["shard_index"]),
            int(result["protocol"]["shard_count"]),
        )
    else:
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
    if artifact_dir is not None and result["evaluator"] != "vae_profile_ddim":
        # After the JSON write, so a CSV bug cannot lose the GPU work. Allowed to
        # raise: the Arrow shard is already durable, and
        # `python -m src.edit_regen.evaluation.regen metrics` re-derives the rest.
        from src.edit_regen.evaluation.regen import (
            artifact_run_directory,
            finalize_artifacts,
        )

        run_dir = artifact_run_directory(
            str(artifact_dir),
            experiment_name(config),
            result["checkpoint_path"],
            dataset_task,
        )
        finalize_artifacts(run_dir, metrics_json_path=output_path)
        print(f"Wrote ReGen evaluation artifacts to {run_dir}")
    return output_path


@hydra.main(
    version_base="1.3", config_path="../../config/run", config_name="evaluate"
)
def main(config: DictConfig) -> None:
    evaluate(config)


if __name__ == "__main__":
    main()
