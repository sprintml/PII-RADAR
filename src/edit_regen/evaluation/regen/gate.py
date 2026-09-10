"""Source-coordinate detection scoring for copy/edit gates.

AI4Privacy and the detection corpora annotate spans, not aligned alternative
profiles, so their gate metrics are the meaningful ones and replacement
accuracy on them would be same-value reconstruction. Ground-truth labels only
define scoring masks and never enter the model, and the caller's training mode
is restored — so this is usable from a training callback as well as the CLI.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

VALIDATION_TASK = "ai4privacy_pii_masking_300k_english_validation"
HOLDOUT_TASK = "ai4privacy_pii_masking_300k_english_10k"
DETECTION_TASKS = (
    "spy_legal_questions",
    "spy_medical_consultations",
    "privasis_zero_vanilla_validation",
    "privasis_zero_hard_validation",
    "privasis_zero_corpus_10k",
)
MODEL_INPUT_KEYS = {
    "input_ids",
    "attention_mask",
    "encoder_input_ids",
    "encoder_attention_mask",
}


def gate_rates(counts: Sequence[int]) -> dict[str, int | float]:
    """Turn one threshold's [tp, fp, fn, tn] into the reported rates."""
    tp, fp, fn, tn = map(int, counts)
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
    }


def validate_thresholds(thresholds: Sequence[float]) -> tuple[float, ...]:
    """Deduplicate and order copy thresholds, rejecting values outside [0, 1]."""
    values = tuple(sorted(set(float(t) for t in thresholds)))
    if not values or any(not 0 <= t <= 1 for t in values):
        raise ValueError("At least one finite copy threshold in [0, 1] is required")
    return values


def select_validation_threshold(result: dict[str, Any]) -> dict[str, Any]:
    """Choose the reported threshold, on the validation task only."""
    if result.get("dataset", {}).get("task") != VALIDATION_TASK:
        raise ValueError("Threshold selection is restricted to English validation")
    # F1 balances precision and recall; break exact ties by specificity, then
    # distance from the conventional threshold for deterministic selection.
    return max(
        result["thresholds"],
        key=lambda r: (r["f1"], -r["fpr"], -abs(r["copy_threshold"] - 0.5)),
    )


@torch.inference_mode()
def evaluate_gate_model(
    *, model, dataset, collator, device,
    batch_size: int = 8, dataloader_num_workers: int = 0,
    thresholds: Sequence[float] = (0.5,), show_progress: bool = True,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Score the original source positions without materializing vocabulary logits.

    Compatible with both the aligned and the span-replacement objectives:
    detection always sees the original source.
    """
    from src.edit_regen.evaluation.regen.masks import _pii_type_masks
    from src.edit_regen.models.losses import label_masks

    thresholds = validate_thresholds(thresholds)
    if batch_size < 1 or dataloader_num_workers < 0:
        raise ValueError("Invalid evaluation loader settings")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")
    device = torch.device(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=dataloader_num_workers, collate_fn=collator)
    threshold_tensor = torch.tensor(thresholds, device=device)
    counts = torch.zeros((len(thresholds), 4), dtype=torch.long, device=device)
    per_type: dict[str, torch.Tensor] = {}
    per_type_samples: dict[str, int] = {}
    was_training = model.training
    started = time.perf_counter()
    seen = 0
    model.eval()
    try:
        for batch_index, batch in enumerate(
            tqdm(loader, desc="Source gate", disable=not show_progress)
        ):
            if max_batches is not None and batch_index >= max_batches:
                break
            model_inputs = {
                k: v.to(device) for k, v in batch.items() if k in MODEL_INPUT_KEYS
            }
            hidden = model.forward_backbone(**model_inputs, use_cache=False)
            # Match the existing generate() gate semantics, including the
            # model dtype's sigmoid rounding at threshold boundaries.
            copy_probabilities = model.copy_gate(hidden).squeeze(-1).sigmoid().float()
            labels = batch["labels"].to(device)
            if copy_probabilities.shape != labels.shape:
                raise ValueError("Gate logits must match original source coordinates")
            copy, edit = label_masks(
                labels=labels,
                attention_mask=model_inputs.get("attention_mask"),
                vocab_size=int(model.get_output_embeddings().out_features),
                copy_token_id=int(model.copy_token_id),
            )
            typed_masks = _pii_type_masks(
                batch=batch, valid_mask=copy | edit, edit_mask=edit,
                padding_side=collator.tokenizer.padding_side,
            )
            predicted_edit = copy_probabilities.unsqueeze(-1) < threshold_tensor
            tp = (predicted_edit & edit.unsqueeze(-1)).sum((0, 1))
            fp = (predicted_edit & copy.unsqueeze(-1)).sum((0, 1))
            counts += torch.stack(
                (tp, fp, edit.sum() - tp, copy.sum() - fp), dim=-1
            )
            for pii_type, mask in typed_masks.items():
                hits = (predicted_edit & mask.unsqueeze(-1)).sum((0, 1))
                pair = torch.stack((hits, mask.sum() - hits), dim=-1)
                if pii_type not in per_type:
                    per_type[pii_type] = torch.zeros_like(pair)
                    per_type_samples[pii_type] = 0
                per_type[pii_type] += pair
                per_type_samples[pii_type] += int(mask.any(dim=1).sum())
            seen += labels.shape[0]
    finally:
        model.train(was_training)
    if not seen:
        raise ValueError("Evaluation dataset produced no examples")
    host_types = {name: value.cpu().tolist() for name, value in per_type.items()}
    rows = []
    for i, (threshold, values) in enumerate(
        zip(thresholds, counts.cpu().tolist(), strict=True)
    ):
        types = {}
        for name, type_counts in sorted(host_types.items()):
            tp, fn = type_counts[i]
            types[name] = {
                "true_positives": tp, "false_negatives": fn,
                "edit_count": tp + fn, "recall": tp / (tp + fn),
                "sample_count": per_type_samples[name],
            }
        rows.append({
            "copy_threshold": threshold,
            **gate_rates(values),
            "pii_type_metrics": types,
        })
    return {
        "sample_count": seen,
        "thresholds": rows,
        "elapsed_seconds": time.perf_counter() - started,
    }


def load_gate_dataset(data_args, tokenizer, encoder_tokenizer,
                      task: str = VALIDATION_TASK,
                      num_samples: int | None = None):
    """Use the existing pinned parser, tokenizer offsets, and source labels.

    Takes data arguments rather than a composed config: constructing
    ``TrainingArguments`` here would reset Accelerate's shared state and break
    an active trainer after its first validation callback.
    """
    from dataclasses import replace

    from src.edit_regen.data.collator import ProfileConditionedRegenDataCollator
    from src.edit_regen.data.registry import instantiate_task

    # Training sample limits must never silently change the benchmark identity.
    benchmark_args = replace(data_args, num_samples=None)
    dataset = instantiate_task(
        task, args=benchmark_args, tokenizer=tokenizer,
        encoder_tokenizer=encoder_tokenizer, num_samples=num_samples,
    )
    collator = ProfileConditionedRegenDataCollator(
        tokenizer=tokenizer, encoder_tokenizer=encoder_tokenizer, mlm=False
    )
    return dataset, collator


__all__ = [
    "DETECTION_TASKS",
    "HOLDOUT_TASK",
    "VALIDATION_TASK",
    "evaluate_gate_model",
    "gate_rates",
    "load_gate_dataset",
    "select_validation_threshold",
    "validate_thresholds",
]
