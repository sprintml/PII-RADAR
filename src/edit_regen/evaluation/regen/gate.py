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

Detection is scored over whole PII, not over tokens. An annotated PII is a true
positive only when the gate marks *every* token of it; miss one token of a
four-token address and the address is one false negative, not three quarters of
a detection. Scoring tokens instead flatters a gate that finds the easy half of
every value -- a partly-detected identifier is still a disclosed identifier --
and it weights each PII by how long it happens to tokenize. A false positive is
a predicted-edit run that covers no annotated targeted PII at all; a run that
covers only part of one is not counted again here, since that PII is already a
false negative and one mistake should be charged once.

``fpr`` and ``off_target_edit_rate`` have no span reading -- there is no such
thing as a negative span -- and stay rates over copy-target *tokens*.

Every metric is computed at each of a grid of copy thresholds in the same pass.
The gate emits a probability per token, so a threshold is a comparison against
scores the forward pass already produced: the whole sweep, per aggregate and
per PII type, is one broadcast axis and costs a few seconds per benchmark.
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
MODEL_INPUT_KEYS = {"input_ids", "attention_mask"}
# The copy-threshold grid every detection run records. One forward pass scores
# all of it -- the threshold is a broadcast axis over gate probabilities the
# model has already produced, about ten seconds of accumulation per 10,000
# documents against a backbone pass that dominates by orders of magnitude -- so
# there is no reason to report a recall without the curve that says whether it
# is a property of the model or of where 0.5 happens to fall. The ends are
# sampled finer than the middle because a trained gate saturates: p(copy) piles
# up against 0 and 1, so the trade-off that barely moves from 0.4 to 0.6 lives
# inside 0.95 to 1.
DETECTION_THRESHOLDS = (
    0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99,
)
# An all-edit classifier can score well on a PII-dense benchmark, and over a
# wide grid it is also the F1 maximum: mark every token and every PII is
# covered, while the containment rule charges a false positive only on the
# documents annotating nothing at all. `fpr` is what tells a detector from a
# constant, so anything reading the grid for a best threshold reads it first.
DEGENERATE_FPR = 0.98
DEGENERATE_RECALL = 0.005


def gate_rates(
    *,
    true_positives: int,
    false_positives: int,
    false_negatives: int,
    copy_tokens_edited: int,
    copy_tokens: int,
) -> dict[str, int | float]:
    """Turn one threshold's span counts and copy-token counts into rates.

    ``true_positives`` are annotated PII the gate marked in full,
    ``false_negatives`` those it left any token of unmarked, and
    ``false_positives`` predicted-edit runs covering no annotated PII -- so
    precision and recall count the same kind of thing and ``f1`` means
    something. ``fpr`` is the token rate it has always been: the share of
    copy-target tokens the gate edited.
    """
    tp = int(true_positives)
    fp = int(false_positives)
    fn = int(false_negatives)
    edited = int(copy_tokens_edited)
    total = int(copy_tokens)
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "pii_count": tp + fn,
        "false_positive_tokens": edited,
        "true_negative_tokens": total - edited,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "fpr": edited / total if total else 0.0,
    }


def validate_thresholds(thresholds: Sequence[float]) -> tuple[float, ...]:
    """Deduplicate and order copy thresholds, rejecting values outside [0, 1]."""
    values = tuple(sorted(set(float(t) for t in thresholds)))
    if not values or any(not 0 <= t <= 1 for t in values):
        raise ValueError("At least one finite copy threshold in [0, 1] is required")
    return values


def eligible_thresholds(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows of a sweep that describe a detector rather than a constant.

    At the top of the grid the gate edits every token: every PII is covered, so
    recall is 1, and under the containment rule the only false positives left
    are documents annotating no PII at all -- which on a PII-dense benchmark
    makes the degenerate end the F1 maximum. At the bottom it edits nothing and
    is perfectly specific. Both are excluded here rather than at each call site,
    so the in-loop monitor and the offline selector agree on what is reportable.
    """
    return [
        row
        for row in rows
        if row["fpr"] < DEGENERATE_FPR and row["recall"] > DEGENERATE_RECALL
    ]


def select_validation_threshold(result: dict[str, Any]) -> dict[str, Any]:
    """Choose the reported threshold, on the validation task only."""
    if result.get("dataset", {}).get("task") != VALIDATION_TASK:
        raise ValueError("Threshold selection is restricted to English validation")
    rows = eligible_thresholds(result["thresholds"])
    if not rows:
        raise ValueError(
            "Every copy threshold in this sweep produced a degenerate gate; "
            "there is no threshold to select"
        )
    # F1 balances precision and recall; break exact ties by specificity, then
    # distance from the conventional threshold for deterministic selection.
    return max(
        rows,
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


def _covered_spans(
    spans: Sequence[tuple[int, tuple[int, ...]]], *, predicted_edit: torch.Tensor
) -> torch.Tensor:
    """Per threshold, how many of these PII have every token predicted edit."""
    n_thresholds = predicted_edit.shape[-1]
    device = predicted_edit.device
    if not spans:
        return torch.zeros(n_thresholds, dtype=torch.long, device=device)
    rows: list[int] = []
    columns: list[int] = []
    span_ids: list[int] = []
    for span_id, (row, positions) in enumerate(spans):
        rows.extend([row] * len(positions))
        columns.extend(positions)
        span_ids.extend([span_id] * len(positions))
    marked = predicted_edit[
        torch.tensor(rows, device=device), torch.tensor(columns, device=device)
    ].long()
    per_span = torch.zeros((len(spans), n_thresholds), dtype=torch.long, device=device)
    per_span.index_add_(0, torch.tensor(span_ids, device=device), marked)
    lengths = torch.tensor(
        [len(positions) for _, positions in spans], device=device
    ).unsqueeze(-1)
    return (per_span == lengths).sum(0)


def _false_positive_runs(
    *,
    predicted_edit: torch.Tensor,
    valid_mask: torch.Tensor,
    edit_mask: torch.Tensor,
) -> torch.Tensor:
    """Per threshold, predicted-edit runs that touch no ground-truth PII token.

    The gate emits no spans of its own, only a per-token verdict, so a
    prediction is a maximal run of adjacent edited tokens. A run overlapping an
    annotated PII is not counted, whether or not it covers the whole of it:
    that PII is already a false negative unless fully covered, and charging the
    same miss to precision as well would make the two metrics disagree about
    how many mistakes were made.
    """
    active = predicted_edit & valid_mask.unsqueeze(-1)
    previous = torch.zeros_like(active)
    previous[:, 1:] = active[:, :-1]
    starts = active & ~previous
    batch_size, width, n_thresholds = active.shape
    # Runs are numbered within a row, then offset so ids are unique batch-wide.
    # Id 0 is reserved for the positions that are in no run at all.
    row_offsets = torch.arange(batch_size, device=active.device).view(-1, 1, 1) * width
    run_ids = (starts.cumsum(dim=1) + row_offsets) * active
    overlaps = (active & edit_mask.unsqueeze(-1)).long()
    flat_ids = run_ids.permute(2, 0, 1).reshape(n_thresholds, -1)
    flat_overlaps = overlaps.permute(2, 0, 1).reshape(n_thresholds, -1)
    total = starts.sum(dim=(0, 1))
    matched = []
    for index in range(n_thresholds):
        per_run = torch.zeros(
            batch_size * width + 1, dtype=torch.long, device=active.device
        )
        per_run.index_add_(0, flat_ids[index], flat_overlaps[index])
        per_run[0] = 0
        matched.append((per_run > 0).sum())
    return total - torch.stack(matched)


def _accumulate_span_types(
    spans: dict[str, list[tuple[int, tuple[int, ...]]]],
    *,
    predicted_edit: torch.Tensor,
    totals: dict[str, torch.Tensor],
    samples: dict[str, int],
) -> None:
    """Add one batch's per-type [found, missed] PII counts, per threshold."""
    for pii_type, type_spans in spans.items():
        found = _covered_spans(type_spans, predicted_edit=predicted_edit)
        pair = torch.stack((found, len(type_spans) - found), dim=-1)
        if pii_type not in totals:
            totals[pii_type] = torch.zeros_like(pair)
            samples[pii_type] = 0
        totals[pii_type] += pair
        samples[pii_type] += len({row for row, _ in type_spans})


@torch.inference_mode()
def evaluate_gate_model(
    *, model, dataset, collator, device,
    batch_size: int = 8, dataloader_num_workers: int = 0,
    thresholds: Sequence[float] = (0.5,), show_progress: bool = True,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Score the original source positions without materializing vocabulary logits."""
    from src.edit_regen.evaluation.regen.masks import (
        _pii_type_masks,
        _pii_type_spans,
    )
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
    # [found PII, missed PII, spurious runs, edited copy tokens, copy tokens]
    counts = torch.zeros((len(thresholds), 5), dtype=torch.long, device=device)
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
            typed_spans = _pii_type_spans(
                batch=batch, valid_mask=copy | edit,
                padding_side=collator.tokenizer.padding_side,
                keep_types=typed_masks.keys(),
            )
            predicted_edit = copy_probabilities.unsqueeze(-1) < threshold_tensor
            # Types can annotate the same PII twice -- FULL_NAME alongside
            # GIVEN_NAME and SURNAME is the common case -- so the document-level
            # count is over distinct token groups, not the sum over types.
            instances = sorted(
                {span for type_spans in typed_spans.values() for span in type_spans}
            )
            tp = _covered_spans(instances, predicted_edit=predicted_edit)
            edited_copy = (predicted_edit & copy.unsqueeze(-1)).sum((0, 1))
            counts += torch.stack(
                (
                    tp,
                    len(instances) - tp,
                    _false_positive_runs(
                        predicted_edit=predicted_edit,
                        valid_mask=copy | edit,
                        edit_mask=edit,
                    ),
                    edited_copy,
                    copy.sum().expand(len(thresholds)),
                ),
                dim=-1,
            )
            _accumulate_span_types(
                typed_spans, predicted_edit=predicted_edit,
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
                # Annotated PII of this type, not tokens: one value, one unit.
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
        found, missed, spurious, edited_copy, copy_total = values
        rows.append({
            "copy_threshold": threshold,
            **gate_rates(
                true_positives=found,
                false_positives=spurious,
                false_negatives=missed,
                copy_tokens_edited=edited_copy,
                copy_tokens=copy_total,
            ),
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


def load_gate_dataset(data_args, tokenizer,
                      task: str = VALIDATION_TASK,
                      num_samples: int | None = None,
                      profile_prefix: bool = False):
    """Use the existing pinned parser, tokenizer offsets, and source labels.

    Takes data arguments rather than a composed config: constructing
    ``TrainingArguments`` here would reset Accelerate's shared state and break
    an active trainer after its first validation callback. ``profile_prefix``
    is the text-conditioned ReGen's layout: the drawn profile goes before the
    document in decoder tokens.
    """
    from src.edit_regen.data.collator import ProfileConditionedRegenDataCollator
    from src.edit_regen.data.registry import instantiate_task

    dataset = instantiate_task(
        task, args=data_args, tokenizer=tokenizer, num_samples=num_samples,
        profile_prefix=profile_prefix,
    )
    collator = ProfileConditionedRegenDataCollator(tokenizer=tokenizer, mlm=False)
    return dataset, collator


__all__ = [
    "AI4PRIVACY_TASKS",
    "DEGENERATE_FPR",
    "DEGENERATE_RECALL",
    "DETECTION_ELIGIBLE_TASKS",
    "DETECTION_TASKS",
    "DETECTION_THRESHOLDS",
    "HOLDOUT_TASK",
    "MULTILINGUAL_TASK",
    "VALIDATION_TASK",
    "eligible_thresholds",
    "evaluate_gate_model",
    "gate_rates",
    "load_gate_dataset",
    "select_validation_threshold",
    "validate_thresholds",
]
