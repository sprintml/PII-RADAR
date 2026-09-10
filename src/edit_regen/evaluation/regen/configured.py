"""Compose a run's config, build its evaluation dataset, and score it."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.edit_regen.data.collator import (
    ProfileConditionedRegenDataCollator,
    RegenTextDocumentDataCollator,
)
from src.edit_regen.data.synthetic.generator import SyntheticPIIEvaluationDataset

from .artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    ROUTE_MATCHED,
    ROUTE_SHUFFLED,
    artifact_run_directory,
    git_commit,
    read_manifest,
    write_manifest,
)
from .loops import evaluate_profile_conditioned_regen, evaluate_regen_copy_gate
from .writer import RecordWriter


@dataclass(frozen=True)
class _SyntheticTask:
    name: str
    stories_path: str
    profiles_path: str
    configured_seed: int


def _resolve_synthetic_task(
    data_args, dataset_configs: Mapping[str, Any]
) -> _SyntheticTask:
    from src.edit_regen.data.factory import resolve_single_task

    resolved = resolve_single_task(
        data_args,
        required=("stories_path", "profiles_path"),
        purpose="ReGen evaluation",
        catalog=dataset_configs,
    )
    task_name = resolved.name
    task_config = resolved.config
    return _SyntheticTask(
        name=task_name,
        stories_path=str(task_config["stories_path"]),
        profiles_path=str(task_config["profiles_path"]),
        configured_seed=int(task_config.get("seed", 123)),
    )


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
        profile_encoder_config_from_config,
        profile_projector_config_from_config,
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

    conditioned = str(model_args.llm_name).startswith("profile_conditioned_regen_")
    set_seed(int(seed))
    model_kwargs = {}
    if conditioned:
        model_kwargs = {
            "profile_encoder_config": profile_encoder_config_from_config(config),
            "profile_projector_config": profile_projector_config_from_config(config),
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


def evaluate_configured_regen(
    *,
    config: Mapping[str, Any],
    dataset_task: str | None = None,
    target_ckpt_path: str | None = None,
    cache_path: str | None = None,
    source_cache_path: str | None = None,
    seed: int = 42,
    batch_size: int = 16,
    dataloader_num_workers: int = 1,
    copy_threshold: float = 0.5,
    num_samples: int | None = None,
    show_progress: bool = True,
    matched_shuffled_conditioning: bool = False,
    matched_shuffled_seed: int = 21_337,
    artifact_dir: str | Path | None = None,
    artifact_checkpoint_sha256: bool = True,
    allow_untrained_initialization: bool = False,
) -> dict[str, Any]:
    """Load a configured ReGen checkpoint and evaluate one dataset task.

    When ``artifact_dir`` is set, per-record counters and a provenance manifest
    are written under
    :func:`~.artifacts.artifact_run_directory`. The returned dictionary is
    unchanged either way: it is dumped verbatim to the frozen metrics JSON, so
    nothing may be added to it.
    """
    from src.edit_regen import models
    from src.edit_regen.data.registry import TASKS, instantiate_task
    from src.edit_regen.config import (
        args_from_config,
        decoder_lora_config_from_config,
        experiment_name,
        profile_encoder_config_from_config,
        profile_projector_config_from_config,
        trainable_components_config_from_config,
    )
    from src.edit_regen.runtime import model_device, set_seed

    model_args, data_args, training_args = args_from_config(config)
    conditioned = str(model_args.llm_name).startswith("profile_conditioned_regen_")
    if matched_shuffled_conditioning and not conditioned:
        raise ValueError(
            "Matched/shuffled conditioning requires a profile-conditioned ReGen model"
        )
    configured_experiment = experiment_name(config)
    seed = int(seed)
    task = None
    task_config = None
    if dataset_task is None:
        task = _resolve_synthetic_task(data_args, TASKS)
        if seed == task.configured_seed:
            raise ValueError(
                f"Evaluation seed {seed} matches the configured cache seed; choose "
                "a different seed to rematch story templates and profiles."
            )
    else:
        task_config = TASKS.get(dataset_task)
        if not isinstance(task_config, Mapping):
            raise KeyError(f"Dataset task {dataset_task!r} was not found")
    model, tokenizer, device = load_evaluation_model(
        config,
        model_args=model_args,
        training_args=training_args,
        target_ckpt_path=target_ckpt_path,
        seed=seed,
        allow_untrained_initialization=allow_untrained_initialization,
    )
    if task_config is None:
        if conditioned:
            if (cache_path is None) != (source_cache_path is None):
                raise ValueError(
                    "Conditioned evaluation cache_path and source_cache_path "
                    "must be provided together"
                )
            if cache_path is not None:
                from src.edit_regen.data.synthetic.cache import (
                    CACHE_MANIFEST_FILENAME,
                )
                from src.edit_regen.data.synthetic.conditioned import (
                    CachedProfileConditionedSyntheticDataset,
                )

                source_manifest_path = (
                    Path(source_cache_path) / CACHE_MANIFEST_FILENAME
                )
                try:
                    source_manifest = json.loads(
                        source_manifest_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError) as error:
                    raise RuntimeError(
                        f"Cannot read evaluation cache manifest: {error}"
                    ) from error
                if int(source_manifest.get("seed", -1)) != seed:
                    raise ValueError(
                        f"Evaluation cache seed {source_manifest.get('seed')} "
                        f"does not match requested seed {seed}"
                    )
                dataset = CachedProfileConditionedSyntheticDataset(
                    args=data_args,
                    tokenizer=tokenizer,
                    encoder_tokenizer=model.encoder_tokenizer,
                    cache_path=cache_path,
                    source_cache_path=source_cache_path,
                    profiles_path=task.profiles_path,
                    num_samples=num_samples,
                )
            else:
                from src.edit_regen.data.synthetic.conditioned import (
                    ProfileConditionedSyntheticEvaluationDataset,
                )

                dataset = ProfileConditionedSyntheticEvaluationDataset(
                    args=data_args,
                    tokenizer=tokenizer,
                    encoder_tokenizer=model.encoder_tokenizer,
                    stories_path=task.stories_path,
                    profiles_path=task.profiles_path,
                    seed=seed,
                    num_samples=num_samples,
                )
        else:
            dataset = SyntheticPIIEvaluationDataset(
                args=data_args,
                tokenizer=tokenizer,
                stories_path=task.stories_path,
                profiles_path=task.profiles_path,
                seed=seed,
                num_samples=num_samples,
            )
        dataset_metadata = {
            "task": task.name,
            "stories_path": task.stories_path,
            "profiles_path": task.profiles_path,
            "configured_seed": task.configured_seed,
            "cache_path": cache_path,
            "source_cache_path": source_cache_path,
        }
    else:
        dataset = instantiate_task(
            dataset_task,
            args=data_args,
            tokenizer=tokenizer,
            encoder_tokenizer=(
                model.encoder_tokenizer if conditioned else None
            ),
            num_samples=num_samples,
        )
        dataset_metadata = {
            "task": dataset_task,
            "dataset_name": task_config.get("dataset_name"),
            "subset": task_config.get("subset"),
            "split": task_config.get("split"),
            "sample_count": len(dataset),
            "skipped_record_count": getattr(dataset, "skipped_record_count", 0),
        }
        for metadata_key in (
            "revision",
            "language",
            "languages",
            "data_files",
            "annotation_source",
            "source_record_count",
            "pii_types",
            # SPY renders its values at load time, so the generator seed and
            # library version are part of the dataset's identity.
            "faker_seed",
            "faker_version",
        ):
            metadata_value = getattr(dataset, metadata_key, None)
            if metadata_value not in (None, [], ()):
                dataset_metadata[metadata_key] = metadata_value
        if conditioned:
            from src.edit_regen.data.contracts import (
                PROFILE_KEYS,
                PROFILE_SERIALIZATION,
            )

            dataset_metadata.update(
                {
                    "conditioning_profile_fields": list(
                        getattr(dataset, "conditioning_profile_fields", PROFILE_KEYS)
                    ),
                    "conditioning_profile_serialization": getattr(
                        dataset,
                        "conditioning_profile_serialization",
                        PROFILE_SERIALIZATION,
                    ),
                }
            )
    if conditioned:
        collator = ProfileConditionedRegenDataCollator(
            tokenizer=tokenizer,
            encoder_tokenizer=model.encoder_tokenizer,
            mlm=False,
        )
        evaluation_function = evaluate_profile_conditioned_regen
    else:
        collator = RegenTextDocumentDataCollator(tokenizer=tokenizer, mlm=False)
        evaluation_function = evaluate_regen_copy_gate
    conditioning_control = None
    run_dir = None
    writer = None
    if artifact_dir is not None:
        run_dir = artifact_run_directory(
            artifact_dir,
            configured_experiment,
            model_args.pretrained_ckpt_path,
            dataset_task,
        )
        writer = RecordWriter(run_dir)
    started = time.perf_counter()
    try:
        if matched_shuffled_conditioning:
            # Imported inside the function: `conditioning` imports from this
            # package at module scope, so a top-level import would be circular.
            from src.edit_regen.evaluation.conditioning import (
                evaluate_matched_shuffled_conditioning,
            )

            conditioning_control = evaluate_matched_shuffled_conditioning(
                model=model,
                dataset=dataset,
                collator=collator,
                device=device,
                batch_size=batch_size,
                dataloader_num_workers=dataloader_num_workers,
                copy_threshold=copy_threshold,
                show_progress=show_progress,
                seed=matched_shuffled_seed,
                record_sinks=(
                    None
                    if writer is None
                    else {
                        ROUTE_MATCHED: writer.sink(ROUTE_MATCHED),
                        ROUTE_SHUFFLED: writer.sink(ROUTE_SHUFFLED),
                    }
                ),
            )
            metrics = conditioning_control.matched
        else:
            metrics = evaluation_function(
                model=model,
                dataset=dataset,
                collator=collator,
                device=device,
                batch_size=batch_size,
                dataloader_num_workers=dataloader_num_workers,
                copy_threshold=copy_threshold,
                show_progress=show_progress,
                record_sink=None if writer is None else writer.sink(ROUTE_MATCHED),
            )
        if writer is not None:
            # Gate the artifact on agreeing with the metrics it must reproduce.
            # On a mismatch nothing is promoted, while the JSON is still written.
            writer.reconcile(ROUTE_MATCHED, metrics)
            if conditioning_control is not None:
                writer.reconcile(ROUTE_SHUFFLED, conditioning_control.shuffled)
            writer.close()
            writer = None
    finally:
        if writer is not None:
            writer.discard()
    evaluation_seconds = time.perf_counter() - started
    result = {
        "schema_version": 4 if conditioned else 3,
        "evaluator": (
            "profile_conditioned_regen" if conditioned else "regen_copy_edit"
        ),
        "experiment": configured_experiment,
        "architecture": model_args.llm_name,
        # Retained for compatibility with schema_version=1 consumers.
        "method": model_args.llm_name,
        "model_name": configured_experiment,
        "base_model": model_args.model_name_or_path,
        "checkpoint_path": model_args.pretrained_ckpt_path,
        "dataset": dataset_metadata,
        "evaluation": {
            "seed": seed,
            "copy_threshold": copy_threshold,
            "batch_size": batch_size,
            "num_samples": num_samples,
            "matched_shuffled_conditioning": bool(matched_shuffled_conditioning),
            "matched_shuffled_seed": int(matched_shuffled_seed),
        },
        "metrics": metrics.to_dict(),
    }
    if conditioning_control is not None:
        result["conditioning_control"] = conditioning_control.to_dict()
    if run_dir is not None:
        write_manifest(
            run_dir,
            _manifest(
                result,
                dataset=dataset,
                model_args=model_args,
                padding_side=collator.tokenizer.padding_side,
                dataloader_num_workers=dataloader_num_workers,
                records=int(metrics_sample_count(metrics)),
                routes=(
                    [ROUTE_MATCHED, ROUTE_SHUFFLED]
                    if conditioning_control is not None
                    else [ROUTE_MATCHED]
                ),
                evaluation_seconds=evaluation_seconds,
                checkpoint_sha256=artifact_checkpoint_sha256,
            ),
        )
    return result


def metrics_sample_count(metrics: Any) -> int:
    gate = getattr(metrics, "gate", metrics)
    return int(gate.sample_count)


def _checkpoint_sha256(path: str | None) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    if not candidate.is_file():
        return None
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tokenizer_provenance(repository: Any, revision: Any) -> dict[str, Any] | None:
    if not repository:
        return None
    return {"repository": str(repository), "revision": revision}


def _manifest(
    result: Mapping[str, Any],
    *,
    dataset: Any,
    model_args: Any,
    padding_side: str,
    dataloader_num_workers: int,
    records: int,
    routes: list[str],
    evaluation_seconds: float,
    checkpoint_sha256: bool,
) -> dict[str, Any]:
    """Assemble the provenance a report must cite.

    The ``dataset`` block is the *same* mapping that goes into the frozen
    metrics JSON, so the two cannot drift.
    """
    checkpoint_path = result.get("checkpoint_path")
    encoder = getattr(dataset, "encoder_tokenizer", None)
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "evaluator": result["evaluator"],
        "metrics_schema_version": result["schema_version"],
        "experiment_name": result["experiment"],
        "architecture": result["architecture"],
        "base_model": result["base_model"],
        "checkpoint_path": (
            None if checkpoint_path is None else str(checkpoint_path)
        ),
        "checkpoint_sha256": (
            _checkpoint_sha256(checkpoint_path) if checkpoint_sha256 else None
        ),
        "decoder_tokenizer": _tokenizer_provenance(
            model_args.model_name_or_path, getattr(model_args, "revision", None)
        ),
        "encoder_tokenizer": _tokenizer_provenance(
            getattr(encoder, "name_or_path", None), None
        ),
        "dataset": dict(result["dataset"]),
        # Same-value targets make `replacement_accuracy` reward copying; the
        # report instructions key their strongest warning off this flag.
        "same_value_targets": bool(getattr(dataset, "same_value_targets", False)),
        "evaluation": {
            **dict(result["evaluation"]),
            "dataloader_num_workers": int(dataloader_num_workers),
            "padding_side": str(padding_side),
        },
        "routes": routes,
        "records": records,
        "shard_count": 1,
        "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "evaluation_seconds": evaluation_seconds,
    }


def finalize_artifacts(
    run_dir: str | Path,
    *,
    metrics_json_path: str | Path | None = None,
) -> Path:
    """Record the metrics-JSON cross-reference, then derive the CSV tables."""
    from .metrics import compute_metrics

    run_dir = Path(run_dir)
    if metrics_json_path is not None:
        manifest = read_manifest(run_dir)
        manifest["metrics_json_path"] = str(metrics_json_path)
        manifest["metrics_json_sha256"] = _file_sha256(metrics_json_path)
        write_manifest(run_dir, manifest)
    compute_metrics(run_dir, metrics_json_path=metrics_json_path)
    return run_dir


def _file_sha256(path: str | Path) -> str | None:
    candidate = Path(path)
    if not candidate.is_file():
        return None
    return hashlib.sha256(candidate.read_bytes()).hexdigest()


__all__ = ["evaluate_configured_regen", "finalize_artifacts"]
