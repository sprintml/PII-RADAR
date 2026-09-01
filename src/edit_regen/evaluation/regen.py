"""Evaluate ReGen copy/edit decisions on freshly rendered synthetic PII stories."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.edit_regen.data.collator import (
    ProfileConditionedRegenDataCollator,
    RegenTextDocumentDataCollator,
)
from src.edit_regen.data.synthetic.generator import SyntheticPIIEvaluationDataset
from src.edit_regen.models.losses import label_masks


@dataclass
class PIITypeMetrics:
    """Edit-token metrics for one PII annotation type."""

    true_positives: int = 0
    false_negatives: int = 0
    sample_count: int = 0
    replacement_correct: int | None = None
    replacement_count: int | None = None

    @property
    def edit_count(self) -> int:
        return self.true_positives + self.false_negatives

    @property
    def tpr(self) -> float | None:
        return CopyEditMetrics._rate(self.true_positives, self.edit_count)

    @property
    def fnr(self) -> float | None:
        return CopyEditMetrics._rate(self.false_negatives, self.edit_count)

    def update(
        self,
        *,
        predicted_copy: torch.Tensor,
        type_mask: torch.Tensor,
        replacement_correct: torch.Tensor | None = None,
    ) -> None:
        """Accumulate predictions at positions belonging to this PII type."""
        if predicted_copy.shape != type_mask.shape:
            raise ValueError("Prediction and PII type masks must have matching shapes.")
        if (
            replacement_correct is not None
            and replacement_correct.shape != type_mask.shape
        ):
            raise ValueError(
                "Replacement correctness and PII type masks must have matching shapes."
            )
        self.true_positives += int((~predicted_copy & type_mask).sum().item())
        self.false_negatives += int((predicted_copy & type_mask).sum().item())
        self.sample_count += int(type_mask.any(dim=1).sum().item())
        if replacement_correct is not None:
            if self.replacement_correct is None:
                self.replacement_correct = 0
                self.replacement_count = 0
            self.replacement_correct += int(
                (replacement_correct & type_mask).sum().item()
            )
            self.replacement_count += int(type_mask.sum().item())

    def to_dict(self) -> dict[str, int | float | None]:
        result: dict[str, int | float | None] = {
            "true_positives": self.true_positives,
            "false_negatives": self.false_negatives,
            "sample_count": self.sample_count,
            "edit_count": self.edit_count,
            "tpr": self.tpr,
            "fnr": self.fnr,
        }
        if self.replacement_count is not None:
            result.update(
                {
                    "replacement_correct": self.replacement_correct,
                    "replacement_count": self.replacement_count,
                    "replacement_accuracy": CopyEditMetrics._rate(
                        int(self.replacement_correct or 0), self.replacement_count
                    ),
                }
            )
        return result


@dataclass
class CopyEditMetrics:
    """Token-level confusion counts with edit treated as the positive class."""

    true_positives: int = 0
    true_negatives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    sample_count: int = 0
    pii_type_metrics: dict[str, PIITypeMetrics] = field(default_factory=dict)

    @staticmethod
    def _rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    @property
    def edit_count(self) -> int:
        return self.true_positives + self.false_negatives

    @property
    def copy_count(self) -> int:
        return self.true_negatives + self.false_positives

    @property
    def token_count(self) -> int:
        return self.edit_count + self.copy_count

    @property
    def tpr(self) -> float | None:
        return self._rate(self.true_positives, self.edit_count)

    @property
    def fnr(self) -> float | None:
        return self._rate(self.false_negatives, self.edit_count)

    @property
    def tnr(self) -> float | None:
        return self._rate(self.true_negatives, self.copy_count)

    @property
    def fpr(self) -> float | None:
        return self._rate(self.false_positives, self.copy_count)

    def update(
        self,
        *,
        predicted_copy: torch.Tensor,
        copy_mask: torch.Tensor,
        edit_mask: torch.Tensor,
        pii_type_masks: Mapping[str, torch.Tensor] | None = None,
        replacement_correct: torch.Tensor | None = None,
    ) -> None:
        """Accumulate one batch of operation predictions and ground truth."""
        if not (predicted_copy.shape == copy_mask.shape == edit_mask.shape):
            raise ValueError("Prediction and target masks must have matching shapes.")
        self.false_negatives += int((predicted_copy & edit_mask).sum().item())
        self.true_positives += int((~predicted_copy & edit_mask).sum().item())
        self.false_positives += int((~predicted_copy & copy_mask).sum().item())
        self.true_negatives += int((predicted_copy & copy_mask).sum().item())
        self.sample_count += int(predicted_copy.shape[0])
        for pii_type, type_mask in (pii_type_masks or {}).items():
            self.pii_type_metrics.setdefault(str(pii_type), PIITypeMetrics()).update(
                predicted_copy=predicted_copy,
                type_mask=type_mask,
                replacement_correct=replacement_correct,
            )

    def to_dict(self) -> dict[str, Any]:
        """Return counts and rates in a JSON-serializable mapping."""
        return {
            "true_positives": self.true_positives,
            "true_negatives": self.true_negatives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "sample_count": self.sample_count,
            "edit_count": self.edit_count,
            "copy_count": self.copy_count,
            "token_count": self.token_count,
            "tpr": self.tpr,
            "tnr": self.tnr,
            "fpr": self.fpr,
            "fnr": self.fnr,
            "pii_type_metrics": {
                pii_type: self.pii_type_metrics[pii_type].to_dict()
                for pii_type in sorted(self.pii_type_metrics)
            },
        }


@dataclass
class ProfileConditionedMetrics:
    """Copy/edit counts plus target-replacement and reconstructed-story quality."""

    gate: CopyEditMetrics
    replacement_correct: int = 0
    replacement_count: int = 0
    story_correct: int = 0
    story_token_count: int = 0
    story_exact_match: int = 0

    def to_dict(self) -> dict[str, Any]:
        result = self.gate.to_dict()
        result.update(
            {
                "replacement_correct": self.replacement_correct,
                "replacement_count": self.replacement_count,
                "replacement_accuracy": (
                    self.replacement_correct / self.replacement_count
                    if self.replacement_count
                    else None
                ),
                "story_correct": self.story_correct,
                "story_token_count": self.story_token_count,
                "story_token_accuracy": (
                    self.story_correct / self.story_token_count
                    if self.story_token_count
                    else None
                ),
                "story_exact_match": self.story_exact_match,
                "story_exact_match_rate": (
                    self.story_exact_match / self.gate.sample_count
                    if self.gate.sample_count
                    else None
                ),
            }
        )
        return result


def _pii_type_masks(
    *,
    batch: Mapping[str, Any],
    valid_mask: torch.Tensor,
    edit_mask: torch.Tensor,
    padding_side: str,
) -> dict[str, torch.Tensor]:
    """Align unpadded per-sample PII positions with a padded token batch."""
    if valid_mask.shape != edit_mask.shape or valid_mask.ndim != 2:
        raise ValueError("Valid and edit masks must have matching [B, T] shapes.")
    if padding_side not in {"left", "right"}:
        raise ValueError(f"Unsupported padding side {padding_side!r}.")
    other_fields = batch.get("other_fields")
    annotations = (
        other_fields.get("pii_positions")
        if isinstance(other_fields, Mapping)
        else None
    )
    if not isinstance(annotations, Sequence) or isinstance(
        annotations, (str, bytes)
    ):
        raise ValueError("ReGen evaluation samples must provide pii_positions.")
    batch_size, width = edit_mask.shape
    if len(annotations) != batch_size:
        raise ValueError("pii_positions must contain one mapping per batch sample.")

    masks: dict[str, torch.Tensor] = {}
    valid_lengths = valid_mask.sum(dim=1).tolist()
    for row_index, (positions_by_type, valid_length) in enumerate(
        zip(annotations, valid_lengths, strict=True)
    ):
        if not isinstance(positions_by_type, Mapping):
            try:
                positions_by_type = dict(positions_by_type)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Each pii_positions annotation must be a mapping."
                ) from error
        valid_length = int(valid_length)
        padding_offset = width - valid_length if padding_side == "left" else 0
        expected_valid = torch.zeros(width, dtype=torch.bool, device=edit_mask.device)
        expected_valid[padding_offset : padding_offset + valid_length] = True
        if not torch.equal(valid_mask[row_index], expected_valid):
            raise ValueError(
                "ReGen evaluation requires contiguous padding matching padding_side."
            )
        for raw_type, raw_positions in positions_by_type.items():
            pii_type = str(raw_type)
            if not isinstance(raw_positions, Sequence) or isinstance(
                raw_positions, (str, bytes)
            ):
                raise ValueError(
                    f"PII positions for {pii_type!r} must be an integer sequence."
                )
            positions: set[int] = set()
            for raw_position in raw_positions:
                if isinstance(raw_position, bool) or not isinstance(raw_position, int):
                    raise ValueError(
                        f"PII positions for {pii_type!r} must contain integers."
                    )
                position = int(raw_position)
                if position < 0 or position >= valid_length:
                    raise ValueError(
                        f"PII position {position} for {pii_type!r} is outside a "
                        f"sequence of length {valid_length}."
                    )
                positions.add(position + padding_offset)
            if not positions:
                continue
            type_mask = masks.setdefault(
                pii_type, torch.zeros_like(edit_mask, dtype=torch.bool)
            )
            type_mask[row_index, sorted(positions)] = True

    union = torch.zeros_like(edit_mask, dtype=torch.bool)
    for type_mask in masks.values():
        union |= type_mask
    if not torch.equal(union, edit_mask):
        raise ValueError(
            "The union of pii_positions must exactly match ground-truth edit tokens."
        )
    return masks


@torch.inference_mode()
def evaluate_regen_copy_gate(
    *,
    model,
    dataset,
    collator,
    device: torch.device | str,
    batch_size: int = 16,
    dataloader_num_workers: int = 1,
    copy_threshold: float = 0.5,
    show_progress: bool = True,
) -> CopyEditMetrics:
    """Evaluate copy/edit decisions produced by ``RegenLM.generate``."""
    batch_size = int(batch_size)
    dataloader_num_workers = int(dataloader_num_workers)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if dataloader_num_workers < 0:
        raise ValueError("dataloader_num_workers must be non-negative")
    if not 0.0 <= copy_threshold <= 1.0:
        raise ValueError("copy_threshold must be between 0 and 1")

    copy_token_id = getattr(model, "copy_token_id", None)
    if copy_token_id is None:
        raise ValueError("ReGen evaluation requires model.copy_token_id")
    unembedding = model.get_output_embeddings()
    vocab_size = getattr(unembedding, "out_features", None)
    if vocab_size is None:
        raise ValueError("ReGen evaluation requires an output embedding vocabulary")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=dataloader_num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device(device)
    metrics = CopyEditMetrics()
    model.eval()

    for batch in tqdm(loader, desc="Evaluating ReGen gate", disable=not show_progress):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        generation = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            copy_threshold=copy_threshold,
        )
        predicted_ids = getattr(generation, "predicted_ids", None)
        if predicted_ids is None or predicted_ids.shape != labels.shape:
            raise ValueError(
                "ReGen generation must return predicted_ids matching the labels"
            )
        copy_mask, edit_mask = label_masks(
            labels=labels,
            attention_mask=attention_mask,
            vocab_size=int(vocab_size),
            copy_token_id=int(copy_token_id),
        )
        pii_type_masks = _pii_type_masks(
            batch=batch,
            valid_mask=copy_mask | edit_mask,
            edit_mask=edit_mask,
            padding_side=collator.tokenizer.padding_side,
        )
        metrics.update(
            predicted_copy=predicted_ids.eq(int(copy_token_id)),
            copy_mask=copy_mask,
            edit_mask=edit_mask,
            pii_type_masks=pii_type_masks,
        )
    return metrics


@torch.inference_mode()
def evaluate_profile_conditioned_regen(
    *,
    model,
    dataset,
    collator,
    device: torch.device | str,
    batch_size: int = 16,
    dataloader_num_workers: int = 1,
    copy_threshold: float = 0.5,
    show_progress: bool = True,
) -> ProfileConditionedMetrics:
    """Evaluate conditioned gate decisions and alternative-profile replacement."""
    batch_size = int(batch_size)
    dataloader_num_workers = int(dataloader_num_workers)
    if batch_size <= 0 or dataloader_num_workers < 0:
        raise ValueError("Invalid conditioned evaluation loader settings")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=dataloader_num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device(device)
    copy_token_id = int(model.copy_token_id)
    vocab_size = int(model.get_output_embeddings().out_features)
    metrics = ProfileConditionedMetrics(gate=CopyEditMetrics())
    model.eval()
    for batch in tqdm(
        loader,
        desc="Evaluating profile-conditioned ReGen",
        disable=not show_progress,
    ):
        model_inputs = {
            key: value.to(device)
            for key, value in batch.items()
            if key
            in {
                "input_ids",
                "attention_mask",
                "encoder_input_ids",
                "encoder_attention_mask",
            }
        }
        labels = batch["labels"].to(device)
        generation = model.generate(**model_inputs, copy_threshold=copy_threshold)
        predicted_ids = generation.predicted_ids
        sequences = generation.sequences
        attention_mask = model_inputs.get("attention_mask")
        copy_mask, edit_mask = label_masks(
            labels=labels,
            attention_mask=attention_mask,
            vocab_size=vocab_size,
            copy_token_id=copy_token_id,
        )
        target = model_inputs["input_ids"].clone()
        target[edit_mask] = labels[edit_mask]
        valid = copy_mask | edit_mask
        correct = sequences.eq(target) & valid
        pii_type_masks = _pii_type_masks(
            batch=batch,
            valid_mask=valid,
            edit_mask=edit_mask,
            padding_side=collator.tokenizer.padding_side,
        )
        metrics.gate.update(
            predicted_copy=predicted_ids.eq(copy_token_id),
            copy_mask=copy_mask,
            edit_mask=edit_mask,
            pii_type_masks=pii_type_masks,
            replacement_correct=correct,
        )
        metrics.replacement_correct += int(correct[edit_mask].sum().item())
        metrics.replacement_count += int(edit_mask.sum().item())
        metrics.story_correct += int(correct.sum().item())
        metrics.story_token_count += int(valid.sum().item())
        metrics.story_exact_match += int((correct | ~valid).all(dim=1).sum().item())
    return metrics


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
) -> dict[str, Any]:
    """Load a configured ReGen checkpoint and evaluate one dataset task."""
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
    if target_ckpt_path is not None:
        model_args.pretrained_ckpt_path = target_ckpt_path

    set_seed(seed)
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
    if matched_shuffled_conditioning:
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
        )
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
    return result


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def _print_results(result: Mapping[str, Any]) -> None:
    metrics = result["metrics"]
    print(
        " ".join(
            (
                f"TP={metrics['true_positives']}",
                f"TN={metrics['true_negatives']}",
                f"FP={metrics['false_positives']}",
                f"FN={metrics['false_negatives']}",
            )
        )
    )
    for pii_type, pii_metrics in metrics["pii_type_metrics"].items():
        values = [
            f"pii_type={pii_type!r}",
            f"samples={pii_metrics['sample_count']}",
            f"TP={pii_metrics['true_positives']}",
            f"FN={pii_metrics['false_negatives']}",
            f"TPR={_format_rate(pii_metrics['tpr'])}",
            f"FNR={_format_rate(pii_metrics['fnr'])}",
        ]
        if "replacement_accuracy" in pii_metrics:
            values.append(
                "replacement_accuracy="
                f"{_format_rate(pii_metrics['replacement_accuracy'])}"
            )
        print(" ".join(values))
    if "replacement_accuracy" in metrics:
        print(
            " ".join(
                (
                    f"replacement_accuracy={_format_rate(metrics['replacement_accuracy'])}",
                    f"story_token_accuracy={_format_rate(metrics['story_token_accuracy'])}",
                    f"story_exact_match_rate={_format_rate(metrics['story_exact_match_rate'])}",
                )
            )
        )
    print(
        " ".join(
            (
                f"TPR={_format_rate(metrics['tpr'])}",
                f"TNR={_format_rate(metrics['tnr'])}",
                f"FPR={_format_rate(metrics['fpr'])}",
                f"FNR={_format_rate(metrics['fnr'])}",
            )
        )
    )


def _output_path(
    output_dir: str,
    model_name: str,
    checkpoint_path: str | None,
    dataset_task: str | None,
    profile_conditioned: bool = False,
) -> Path:
    run_name = model_name
    if checkpoint_path:
        checkpoint = Path(checkpoint_path)
        run_name = checkpoint.parent.name or checkpoint.stem
    evaluation_name = dataset_task or "fresh_synthetic"
    metric_name = (
        "profile_conditioned_metrics" if profile_conditioned else "copy_edit_metrics"
    )
    return Path(output_dir) / run_name / f"{evaluation_name}_{metric_name}.json"
