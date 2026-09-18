"""Evaluate a Hydra-configured experiment: ReGen detection or profile-LM sampling."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.edit_regen.config import with_run_model_config
from src.edit_regen.evaluation.artifact_io import shard_path
from src.edit_regen.evaluation.regen.detection import (
    DETECTION_PHASES,
    evaluate_detection_phase,
)
from src.edit_regen.evaluation.regen.gate import DETECTION_THRESHOLDS


def _optional(options, name: str, cast):
    value = options.get(name)
    return None if value is None else cast(value)


def _evaluate_profile_lm(config: DictConfig, options, *, checkpoint: str | None) -> Path:
    """Sample a trained profile LM, score the cohort, and persist its metrics."""
    from src.edit_regen.evaluation.profile_lm import evaluate_configured_profile_lm

    if options.get("dataset_task") is not None:
        raise ValueError(
            "Profile-LM evaluation samples from the model's own prior; "
            "evaluation.dataset_task does not apply"
        )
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
        samples_path=_optional(settings, "samples_path", str),
        reference_cohort_path=_optional(settings, "reference_cohort_path", str),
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


def _evaluate_regen(config: DictConfig, options, *, checkpoint: str | None) -> Path:
    """Score a ReGen checkpoint's detection on the benchmarks the phase names."""
    phase = str(options.get("phase", "detection"))
    if phase not in DETECTION_PHASES:
        raise ValueError(
            f"Unknown evaluation.phase {phase!r}; expected "
            + " or ".join(repr(name) for name in DETECTION_PHASES)
        )
    written = evaluate_detection_phase(
        config,
        phase=phase,
        output_dir=str(options.output_dir),
        target_ckpt_path=checkpoint,
        dataset_task=_optional(options, "dataset_task", str),
        tasks=(
            [str(task) for task in options.tasks]
            if options.get("tasks") is not None
            else None
        ),
        # Null means the standard grid, so a curve is the default artifact and
        # naming a threshold is what takes an override, not the other way round.
        thresholds=(
            [float(value) for value in options.thresholds]
            if options.get("thresholds") is not None
            else DETECTION_THRESHOLDS
        ),
        selection_json=_optional(options, "selection_json", str),
        num_samples=_optional(options, "num_samples", int),
        batch_size=int(options.batch_size),
        dataloader_num_workers=int(options.get("dataloader_num_workers", 0)),
        seed=int(options.seed),
        allow_untrained_initialization=bool(
            options.get("allow_untrained_initialization", False)
        ),
        hash_checkpoint=bool(options.get("checkpoint_sha256", True)),
    )
    for path in written:
        print(f"Saved {phase} evaluation results to {path}")
    return written[-1]


def evaluate(config: DictConfig) -> Path:
    """Evaluate one composed experiment and persist its metrics."""
    # The preset decides what to score; the run being scored decides what the
    # model is, so every model.* section comes from the resolved config saved
    # beside its checkpoint rather than from the preset's defaults.
    config = with_run_model_config(config)
    options = config.evaluation
    checkpoint = _optional(options, "target_ckpt_path", str)
    if str(config.model.architecture.llm_name).startswith("profile_lm_"):
        return _evaluate_profile_lm(config, options, checkpoint=checkpoint)
    return _evaluate_regen(config, options, checkpoint=checkpoint)


@hydra.main(
    version_base="1.3", config_path="../../config/run", config_name="evaluate"
)
def main(config: DictConfig) -> None:
    evaluate(config)


if __name__ == "__main__":
    main()
