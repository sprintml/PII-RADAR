"""Source-coordinate detection scoring for copy/edit gates.

AI4Privacy and the detection corpora annotate spans, not aligned alternative
profiles, so their gate metrics are the meaningful ones and replacement
accuracy on them would be same-value reconstruction. Ground-truth labels only
define scoring masks and never enter the model, and the caller's training mode
is restored — so this is usable from a training callback as well as the CLI.

The positives are the PII the editor targets, which is the PII its profile
schema has a field for. These corpora also annotate types it is trained to copy
(times, usernames, titles); those tokens are copy targets here, and how often
the gate edits them anyway is reported per type as ``off_target_metrics``
rather than as a missed edit.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

VALIDATION_TASK = "ai4privacy_pii_masking_300k_english_validation"
# 10,000 records carrying targeted PII plus every edit-free document in the same
# prefix, with membership frozen in a manifest rather than implied by whatever
# the loader currently filters. It replaces the positives-only
# `ai4privacy_pii_masking_300k_english_10k`, on which `fpr` and
# `off_target_edit_rate` were measured only over documents that also held an
# edit, and were optimistic for exactly that reason.
HOLDOUT_TASK = "ai4privacy_english_10k_holdout"
MULTILINGUAL_TASK = "ai4privacy_pii_masking_300k_validation"
# The transfer benchmarks: the default sweep for phase=detection.
DETECTION_TASKS = (
    "spy_legal_questions",
    "spy_medical_consultations",
    "privasis_zero_vanilla_validation",
    "privasis_zero_hard_validation",
    "privasis_zero_corpus_10k",
)
# AI4Privacy annotates the same kind of spans and scores the same way, so it is
# a legitimate fixed-threshold detection benchmark. It is in-domain rather than
# transfer, so naming it is deliberate and it stays out of the default sweep.
AI4PRIVACY_TASKS = (VALIDATION_TASK, HOLDOUT_TASK, MULTILINGUAL_TASK)
DETECTION_ELIGIBLE_TASKS = DETECTION_TASKS + AI4PRIVACY_TASKS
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


def _accumulate_types(
    masks: dict[str, torch.Tensor],
    *,
    predicted_edit: torch.Tensor,
    totals: dict[str, torch.Tensor],
    samples: dict[str, int],
) -> None:
    """Add one batch's per-type [edited, not edited] counts, per threshold."""
    for pii_type, mask in masks.items():
        hits = (predicted_edit & mask.unsqueeze(-1)).sum((0, 1))
        pair = torch.stack((hits, mask.sum() - hits), dim=-1)
        if pii_type not in totals:
            totals[pii_type] = torch.zeros_like(pair)
            samples[pii_type] = 0
        totals[pii_type] += pair
        samples[pii_type] += int(mask.any(dim=1).sum())


@torch.inference_mode()
def evaluate_gate_model(
    *, model, dataset, collator, device,
    batch_size: int = 8, dataloader_num_workers: int = 0,
    thresholds: Sequence[float] = (0.5,), show_progress: bool = True,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Score the original source positions without materializing vocabulary logits."""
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
    per_off_type: dict[str, torch.Tensor] = {}
    per_off_type_samples: dict[str, int] = {}
    off_target_counts = torch.zeros(
        (len(thresholds), 2), dtype=torch.long, device=device
    )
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
            hidden = model.forward_backbone(**model_inputs)
            # Match generate()'s gate semantics, including the model dtype's
            # sigmoid rounding at threshold boundaries.
            copy_probabilities = (
                model.copy_gate(hidden).squeeze(-1).sigmoid().float()
            )
            labels = batch["labels"].to(device)
            if copy_probabilities.shape != labels.shape:
                raise ValueError("Gate logits must match original source coordinates")
            copy, edit = label_masks(
                labels=labels,
                attention_mask=model_inputs.get("attention_mask"),
                vocab_size=int(model.get_output_embeddings().out_features),
                copy_token_id=int(model.copy_token_id),
            )
            typed_masks, off_target_masks = _pii_type_masks(
                batch=batch, valid_mask=copy | edit, edit_mask=edit,
                padding_side=collator.tokenizer.padding_side,
            )
            predicted_edit = copy_probabilities.unsqueeze(-1) < threshold_tensor
            tp = (predicted_edit & edit.unsqueeze(-1)).sum((0, 1))
            fp = (predicted_edit & copy.unsqueeze(-1)).sum((0, 1))
            counts += torch.stack(
                (tp, fp, edit.sum() - tp, copy.sum() - fp), dim=-1
            )
            _accumulate_types(
                typed_masks, predicted_edit=predicted_edit,
                totals=per_type, samples=per_type_samples,
            )
            _accumulate_types(
                off_target_masks, predicted_edit=predicted_edit,
                totals=per_off_type, samples=per_off_type_samples,
            )
            if off_target_masks:
                # Types may share a token, so the aggregate counts the union.
                union = torch.stack(list(off_target_masks.values())).any(dim=0)
                edited = (predicted_edit & union.unsqueeze(-1)).sum((0, 1))
                off_target_counts += torch.stack(
                    (edited, union.sum() - edited), dim=-1
                )
            seen += labels.shape[0]
    finally:
        model.train(was_training)
    if not seen:
        raise ValueError("Evaluation dataset produced no examples")
    host_types = {name: value.cpu().tolist() for name, value in per_type.items()}
    host_off_types = {
        name: value.cpu().tolist() for name, value in per_off_type.items()
    }
    host_off_counts = off_target_counts.cpu().tolist()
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
        off_types = {}
        for name, type_counts in sorted(host_off_types.items()):
            edited, copied = type_counts[i]
            off_types[name] = {
                "edited_tokens": edited, "copied_tokens": copied,
                "token_count": edited + copied,
                "edit_rate": edited / (edited + copied),
                "sample_count": per_off_type_samples[name],
            }
        edited, copied = host_off_counts[i]
        rows.append({
            "copy_threshold": threshold,
            **gate_rates(values),
            # The share of PII the editor does not target that the gate edits
            # anyway; these tokens are copy targets, so this is part of `fpr`.
            "off_target_edit_rate": (
                edited / (edited + copied) if edited + copied else 0.0
            ),
            "off_target_tokens": edited + copied,
            "pii_type_metrics": types,
            "off_target_metrics": off_types,
        })
    return {
        "sample_count": seen,
        "thresholds": rows,
        "elapsed_seconds": time.perf_counter() - started,
    }


def load_gate_dataset(data_args, tokenizer, encoder_tokenizer,
                      task: str = VALIDATION_TASK,
                      num_samples: int | None = None,
                      profile_prefix: bool = False):
    """Use the existing pinned parser, tokenizer offsets, and source labels.

    Takes data arguments rather than a composed config: constructing
    ``TrainingArguments`` here would reset Accelerate's shared state and break
    an active trainer after its first validation callback. ``profile_prefix``
    is the text-conditioned ReGen's layout: the drawn profile goes before the
    document in decoder tokens instead of into ``encoder_input_ids``.
    """
    from dataclasses import replace

    from src.edit_regen.data.collator import ProfileConditionedRegenDataCollator
    from src.edit_regen.data.registry import instantiate_task

    # Training sample limits must never silently change the benchmark identity.
    benchmark_args = replace(data_args, num_samples=None)
    dataset = instantiate_task(
        task, args=benchmark_args, tokenizer=tokenizer,
        encoder_tokenizer=encoder_tokenizer, num_samples=num_samples,
        profile_prefix=profile_prefix,
    )
    collator = ProfileConditionedRegenDataCollator(
        tokenizer=tokenizer, encoder_tokenizer=encoder_tokenizer, mlm=False
    )
    return dataset, collator


__all__ = [
    "AI4PRIVACY_TASKS",
    "DETECTION_ELIGIBLE_TASKS",
    "DETECTION_TASKS",
    "HOLDOUT_TASK",
    "MULTILINGUAL_TASK",
    "VALIDATION_TASK",
    "evaluate_gate_model",
    "gate_rates",
    "load_gate_dataset",
    "select_validation_threshold",
    "validate_thresholds",
]
