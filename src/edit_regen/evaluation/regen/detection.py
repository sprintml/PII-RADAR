"""The detection evaluation phases: one checkpoint, one or more benchmark tasks.

Detection benchmarks annotate spans, not aligned alternative profiles, so the
gate metrics are the only ones measured; nothing here decodes what the editor
would write. Two rules are load bearing and are enforced here rather than left
to the caller:

* Every task records the whole threshold grid. One forward pass scores all of
  it, and a recall that comes without its curve cannot be told apart from a
  threshold that happens to suit one corpus.
* Selection is never computed on a holdout or on the transfer benchmarks. It
  runs on the AI4Privacy English validation task under ``phase=gate``, and
  reaches any other task only as a frozen ``selection_json``.

Recording a sweep is not selecting on it, which is what keeps the second rule
true while the first one holds: ``select_validation_threshold`` refuses any
task but English validation, and ``phase=detection`` never calls it, so a curve
on the holdout cannot quietly become a threshold chosen on the holdout.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.edit_regen.config import args_from_config
from src.edit_regen.models import resolve_model_checkpoint

from .gate import (
    DETECTION_ELIGIBLE_TASKS,
    DETECTION_TASKS,
    HOLDOUT_TASK,
    VALIDATION_TASK,
    evaluate_gate_model,
    load_gate_dataset,
    select_validation_threshold,
    validate_thresholds,
)

DETECTION_PHASES = ("gate", "detection")
# Records carrying targeted PII that the frozen holdout pins. Its manifest also
# pins the edit-free documents in the same prefix, so the task is larger than
# this and is checked against the manifest rather than against a total.
HOLDOUT_RECORD_COUNT = 10_000
SCHEMA_VERSION = 3


def load_evaluation_model(
    config,
    *,
    model_args,
    training_args,
    target_ckpt_path: str | None,
    seed: int,
    allow_untrained_initialization: bool = False,
):
    """Load the checkpoint under evaluation, in eval mode, on the eval device.

    ``pretrained_ckpt_path`` wins over the preset's warm-start import, so a
    null ``target_ckpt_path`` would silently evaluate the *untrained*
    initialization adapter. That mode is occasionally wanted — an untrained
    copy-gate calibration — so it is available, but only when asked for by
    name.
    """
    from src.edit_regen.config import (
        decoder_lora_config_from_config,
        trainable_components_config_from_config,
    )
    from src.edit_regen import models
    from src.edit_regen.runtime import model_device, set_seed

    if target_ckpt_path is not None:
        model_args.pretrained_ckpt_path = target_ckpt_path
    elif not allow_untrained_initialization:
        raise ValueError(
            "evaluation.target_ckpt_path is null, which would evaluate the "
            "untrained initialization adapter. Set a checkpoint, or set "
            "evaluation.allow_untrained_initialization=true to mean it."
        )

    regen_heads = str(model_args.llm_name).startswith((
        "non_conditioned_regen_",
        "text_profile_conditioned_regen_",
    ))
    set_seed(int(seed))
    model_kwargs = {}
    if regen_heads:
        model_kwargs = {
            "decoder_lora_config": decoder_lora_config_from_config(config),
            "trainable_components_config": trainable_components_config_from_config(
                config
            ),
        }
    model, tokenizer = models.load_model_and_tokenizer(
        model_args, training_args, **model_kwargs
    )
    device = model_device()
    model = model.to(device)
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    model.eval()
    model.config.use_cache = True
    return model, tokenizer, device


def _file_sha256(path: str | Path) -> str | None:
    candidate = Path(path)
    if not candidate.is_file():
        return None
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
        # Why records were dropped and what the retained ones are, so a filter
        # that moves shows up in the artifact instead of silently redefining
        # the benchmark between two runs that look comparable.
        "skipped_reasons", "record_kind_counts",
        "record_manifest", "record_manifest_header",
        "conditioning_profile_serialization", "conditioning_profile_fields",
        "conditioning_profiles_path", "profile_seed",
        "targeted_pii_types",
    )
    metadata = {"task": task, "sample_count": len(dataset)}
    for field in fields:
        if hasattr(dataset, field):
            metadata[field] = getattr(dataset, field)
    return metadata


def _write_result(path: Path, result: dict[str, Any]) -> None:
    """Publish one result atomically, so a crash cannot leave a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _resolve_thresholds(
    *, thresholds: Sequence[float], selection: dict[str, Any] | None,
) -> tuple[float, ...]:
    """The grid to score, always holding the thresholds a reader will look for.

    0.5 is in every sweep because it is what the fixed-threshold tables and the
    plots read, and a carried-in selection adds its own so the artifact can be
    read at the threshold it was run under without interpolating.
    """
    values = set(validate_thresholds(thresholds))
    values.add(0.5)
    if selection is not None:
        values.add(select_validation_threshold(selection)["copy_threshold"])
    return tuple(sorted(values))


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
    selection_json: str | None, num_samples: int | None, batch_size: int,
    dataloader_num_workers: int = 0, seed: int,
    allow_untrained_initialization: bool, hash_checkpoint: bool = True,
) -> list[Path]:
    """Run one detection phase and return the result paths it wrote."""
    if phase not in DETECTION_PHASES:
        raise ValueError(f"Unknown detection phase {phase!r}")
    if phase == "detection":
        requested = tuple(tasks) if tasks else DETECTION_TASKS
        unknown = sorted(set(requested) - set(DETECTION_ELIGIBLE_TASKS))
        if unknown:
            raise ValueError(f"Unknown detection tasks: {unknown}")
    else:
        requested = (dataset_task or VALIDATION_TASK,)
        if requested[0] not in {VALIDATION_TASK, HOLDOUT_TASK}:
            raise ValueError(
                f"phase={phase!r} scores {VALIDATION_TASK} or {HOLDOUT_TASK}; "
                f"got {requested[0]!r}"
            )
    # The holdout's membership manifest *is* the benchmark, so there is no
    # count to cap against: any cap at all would resample it.
    if HOLDOUT_TASK in requested and num_samples is not None:
        raise ValueError(
            f"{HOLDOUT_TASK} is pinned by its membership manifest; "
            "evaluation.num_samples would resample it"
        )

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
    checkpoint_sha256 = (
        _file_sha256(checkpoint_path)
        if hash_checkpoint and checkpoint_path is not None
        else None
    )
    if selection is not None:
        _verify_selection(
            selection, checkpoint_path=checkpoint_path, model=model, seed=seed,
            checkpoint_sha256=checkpoint_sha256,
        )

    root = Path(output_dir)
    written: list[Path] = []
    for task in requested:
        resolved = _resolve_thresholds(thresholds=thresholds, selection=selection)
        dataset, collator = load_gate_dataset(
            data_args, tokenizer, task=task,
            num_samples=num_samples,
            profile_prefix=bool(getattr(model, "profile_prefix", False)),
        )
        if task == HOLDOUT_TASK:
            # The manifest can be rebuilt; the holdout's headline claim -- that
            # it scores 10,000 documents the editor must rewrite -- cannot
            # change without the artifact saying so.
            targeted = dataset.record_kind_counts["targeted"]
            if targeted != HOLDOUT_RECORD_COUNT:
                raise ValueError(
                    f"{HOLDOUT_TASK} holds {targeted} records with targeted "
                    f"PII, not the {HOLDOUT_RECORD_COUNT} it pins"
                )
        result = evaluate_gate_model(
            model=model, dataset=dataset, collator=collator, device=device,
            batch_size=batch_size, dataloader_num_workers=dataloader_num_workers,
            thresholds=resolved,
        )
        result.update({
            "schema_version": SCHEMA_VERSION,
            "phase": phase,
            "metric_scope": "original-source-span-detection",
            "checkpoint_path": checkpoint_path,
            "checkpoint_sha256": checkpoint_sha256,
            "model_metadata": model.checkpoint_metadata(),
            "dataset": _dataset_metadata(dataset, task),
            "seed": seed,
            "selection_json": selection_json,
            "hydra_overrides": _hydra_overrides(),
        })
        if phase == "gate" and task == VALIDATION_TASK and selection is None:
            try:
                result["selected_threshold"] = select_validation_threshold(result)[
                    "copy_threshold"
                ]
            except ValueError:
                # Every threshold in the sweep produced a constant classifier.
                # The sweep is the evidence for that, so it is written and the
                # null says no threshold was selectable -- raising here would
                # discard a finished GPU run to report what the artifact
                # already shows.
                result["selected_threshold"] = None
        if selection is not None:
            result["selected_threshold"] = select_validation_threshold(selection)[
                "copy_threshold"
            ]
            result["selection_json_sha256"] = _file_sha256(selection_json)

        path = root / f"{task}_{phase}_metrics.json"
        _write_result(path, result)
        written.append(path)
    return written


__all__ = [
    "DETECTION_PHASES",
    "HOLDOUT_RECORD_COUNT",
    "SCHEMA_VERSION",
    "evaluate_detection_phase",
    "load_evaluation_model",
]
