"""Evaluate a Hydra-configured experiment: ReGen detection."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.edit_regen.config import with_run_model_config
from src.edit_regen.evaluation.regen.detection import (
    DETECTION_PHASES,
    evaluate_detection_phase,
)
from src.edit_regen.evaluation.regen.gate import DETECTION_THRESHOLDS


def _optional(options, name: str, cast):
    value = options.get(name)
    return None if value is None else cast(value)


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
    return _evaluate_regen(config, options, checkpoint=checkpoint)


@hydra.main(
    version_base="1.3", config_path="../../config/pii-radar", config_name="evaluate"
)
def main(config: DictConfig) -> None:
    evaluate(config)


if __name__ == "__main__":
    main()
