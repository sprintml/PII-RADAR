"""Detection and variable-length regeneration evaluation phases.

Detection benchmarks annotate spans, not aligned alternative profiles, so the
gate metrics are the meaningful ones. Three rules are load bearing and are
enforced here rather than left to the caller:

* A threshold grid is only computed on the AI4Privacy English validation task.
* The frozen 10k holdout runs at 0.5, or at a threshold already selected on
  validation and frozen into a selection artifact, over all 10,000 records.
* Selection is never computed on a holdout or on the transfer benchmarks.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.edit_regen.config import args_from_config
from src.edit_regen.models import resolve_model_checkpoint

from .configured import _file_sha256, load_evaluation_model
from .gate import (
    DETECTION_TASKS,
    HOLDOUT_TASK,
    VALIDATION_TASK,
    evaluate_gate_model,
    load_gate_dataset,
    select_validation_threshold,
    validate_thresholds,
)
from .replacement import (
    evaluate_regeneration_model,
    resolve_replacement_configuration,
)

HOLDOUT_RECORD_COUNT = 10_000
SCHEMA_VERSION = 1


def _hydra_overrides() -> list[str] | None:
    """Record the overrides this job composed from, when running under Hydra."""
    try:
        from hydra.core.hydra_config import HydraConfig

        return list(HydraConfig.get().overrides.task)
    except Exception:
        return None


def _dataset_metadata(dataset, task: str) -> dict[str, Any]:
    """Record whatever provenance the task's loader exposes."""
    fields = (
        "revision", "data_files", "source_record_count", "skipped_record_count",
        "conditioning_profile_serialization", "conditioning_profile_fields",
        "same_value_targets",
    )
    metadata = {"task": task, "sample_count": len(dataset)}
    for field in fields:
        if hasattr(dataset, field):
            metadata[field] = getattr(dataset, field)
    return metadata


def _write_result(path: Path, result: dict[str, Any]) -> None:
    """Publish one result atomically, so a later phase cannot truncate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _resolve_thresholds(
    *, task: str, thresholds: Sequence[float], selection: dict[str, Any] | None,
) -> tuple[float, ...]:
    """Apply the selection rules that keep the holdout honest."""
    values = validate_thresholds(thresholds)
    if selection is not None:
        selected = select_validation_threshold(selection)["copy_threshold"]
        return tuple(sorted({0.5, selected}))
    if task != VALIDATION_TASK and values != (0.5,):
        raise ValueError(
            f"A threshold grid is only defensible on {VALIDATION_TASK}; use "
            "evaluation.selection_json to carry a validation-selected "
            "threshold onto another task."
        )
    return values


def _verify_selection(
    selection: dict[str, Any], *, checkpoint_path: str | None, model, seed: int,
    checkpoint_sha256: str | None,
) -> None:
    """A frozen threshold is only valid for the checkpoint it was chosen on."""
    recorded = selection.get("checkpoint_path")
    if recorded is not None:
        recorded = str(resolve_model_checkpoint(recorded).resolve())
    if recorded != checkpoint_path:
        raise ValueError("Validation calibration and holdout must use the same checkpoint")
    if checkpoint_path is None and selection.get("seed") != seed:
        raise ValueError("Untrained copy-gate calibration must use the same initialization seed")
    if (
        selection.get("checkpoint_sha256") is not None
        and checkpoint_sha256 is not None
        and selection["checkpoint_sha256"] != checkpoint_sha256
    ):
        raise ValueError("Checkpoint changed since validation threshold calibration")
    if (
        selection.get("model_metadata") is not None
        and selection["model_metadata"] != model.checkpoint_metadata()
    ):
        raise ValueError("Model configuration differs from validation threshold calibration")


def evaluate_detection_phase(
    config, *, phase: str, output_dir: str | Path, target_ckpt_path: str | None,
    dataset_task: str | None, tasks: Sequence[str] | None, thresholds: Sequence[float],
    selection_json: str | None, num_samples: int | None, batch_size: int, seed: int,
    paired_cache: str | None, paired_num_samples: int | None,
    replacement_objective: str | None, canvas_slots: int,
    allow_untrained_initialization: bool, artifact_checkpoint_sha256: bool = True,
) -> list[Path]:
    """Run one detection phase and return the result paths it wrote."""
    from src.edit_regen.models.replacement_canvas import regenerate

    if phase not in {"gate", "paired", "detection"}:
        raise ValueError(f"Unknown detection phase {phase!r}")
    if phase == "detection":
        requested = tuple(tasks) if tasks else DETECTION_TASKS
        unknown = sorted(set(requested) - set(DETECTION_TASKS))
        if unknown:
            raise ValueError(f"Unknown detection tasks: {unknown}")
        if validate_thresholds(thresholds) != (0.5,):
            raise ValueError(
                "The transfer benchmarks report a fixed threshold; selection "
                f"belongs on {VALIDATION_TASK}."
            )
    else:
        requested = (dataset_task or VALIDATION_TASK,)
        if requested[0] not in {VALIDATION_TASK, HOLDOUT_TASK}:
            raise ValueError(
                f"phase={phase!r} scores {VALIDATION_TASK} or {HOLDOUT_TASK}; "
                f"got {requested[0]!r}"
            )
        if requested[0] == HOLDOUT_TASK and num_samples not in (
            None, HOLDOUT_RECORD_COUNT
        ):
            raise ValueError(
                f"The frozen holdout must retain all {HOLDOUT_RECORD_COUNT} records"
            )
    if phase == "paired" and not paired_cache:
        raise ValueError("phase=paired requires evaluation.paired_cache")

    selection = (
        json.loads(Path(selection_json).read_text()) if selection_json else None
    )
    model_args, data_args, training_args = args_from_config(config)
    checkpoint_path = (
        str(resolve_model_checkpoint(target_ckpt_path).resolve())
        if target_ckpt_path is not None else None
    )
    model, tokenizer, device = load_evaluation_model(
        config, model_args=model_args, training_args=training_args,
        target_ckpt_path=checkpoint_path, seed=seed,
        allow_untrained_initialization=allow_untrained_initialization,
    )
    identity_path = checkpoint_path or str(model_args.initialization_ckpt_path)
    checkpoint_sha256 = (
        _file_sha256(identity_path) if artifact_checkpoint_sha256 else None
    )
    if selection is not None:
        _verify_selection(
            selection, checkpoint_path=checkpoint_path, model=model, seed=seed,
            checkpoint_sha256=checkpoint_sha256,
        )

    decoder = None
    if phase == "paired" or model.replacement_objective is not None:
        decoder = resolve_replacement_configuration(
            model=model, checkpoint_path=checkpoint_path,
            replacement_objective=replacement_objective,
            canvas_slots=canvas_slots, blank_token_id=tokenizer.pad_token_id,
        )

    root = Path(output_dir)
    written: list[Path] = []
    for task in requested:
        resolved = _resolve_thresholds(
            task=task, thresholds=thresholds, selection=selection
        )
        dataset, collator = load_gate_dataset(
            data_args, tokenizer, model.encoder_tokenizer, task=task,
            num_samples=num_samples,
        )
        result = evaluate_gate_model(
            model=model, dataset=dataset, collator=collator, device=device,
            batch_size=batch_size, thresholds=resolved,
        )
        result.update({
            "schema_version": SCHEMA_VERSION,
            "phase": phase,
            "metric_scope": "original-source-token-detection",
            "checkpoint_path": checkpoint_path,
            "initialization_checkpoint": str(model_args.initialization_ckpt_path),
            "checkpoint_sha256": checkpoint_sha256,
            "model_metadata": model.checkpoint_metadata(),
            "dataset": _dataset_metadata(dataset, task),
            "conditioning_metadata_note": (
                "dataset.conditioning_profile_* describes actual encoder input; "
                "model_metadata.target_profile_* is the unchanged checkpoint contract"
            ),
            "replacement_decoding": {**(decoder or {}), "applied": False},
            "seed": seed,
            "selection_json": selection_json,
            "hydra_overrides": _hydra_overrides(),
        })
        if task == VALIDATION_TASK and selection is None:
            result["selected_threshold"] = select_validation_threshold(result)[
                "copy_threshold"
            ]
        if selection is not None:
            result["selected_threshold"] = select_validation_threshold(selection)[
                "copy_threshold"
            ]
            result["selection_json_sha256"] = _file_sha256(selection_json)
        result["paired_regeneration_requested"] = phase == "paired"

        path = root / f"{task}_{phase}_metrics.json"
        # Publish the gate benchmark before the optional regeneration pass, so
        # a decoder failure cannot lose the detection work.
        _write_result(path, result)
        written.append(path)

        if phase == "paired":
            from src.edit_regen.data.collator import ReplacementRegenDataCollator
            from src.edit_regen.data.natural import CachedNaturalProfileDataset

            paired = CachedNaturalProfileDataset(
                cache_path=paired_cache, split="validation", tokenizer=tokenizer,
                encoder_tokenizer=model.encoder_tokenizer,
            )
            paired.validate_canvas_capacity(
                decoder["canvas_slots"], decoder["replacement_objective"]
            )
            result["regeneration"] = evaluate_regeneration_model(
                model=model, dataset=paired,
                collator=ReplacementRegenDataCollator(
                    tokenizer=tokenizer,
                    encoder_tokenizer=model.encoder_tokenizer, mlm=False,
                ),
                device=device, regenerate=regenerate,
                generation_kwargs={
                    "canvas_slots": decoder["canvas_slots"],
                    "blank_token_id": decoder["special_token_id"],
                },
                replacement_objective=decoder["replacement_objective"],
                batch_size=batch_size, num_samples=paired_num_samples,
            )
            result["replacement_decoding"] = {**decoder, "applied": True}
            result["paired_cache"] = str(paired_cache)
            _write_result(path, result)
    return written


__all__ = ["HOLDOUT_RECORD_COUNT", "evaluate_detection_phase"]
