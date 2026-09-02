"""Deterministic full-cohort evaluation for profile reconstruction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_VALUE,
)


@dataclass(frozen=True)
class ProfileReconstructionEvaluation:
    metrics: dict[str, float | int | bool]
    predictions: tuple[tuple[int, ...], ...]
    conditioning_matrix: Tensor | None = None


def largest_equal_length_cohort(
    records: Sequence[Mapping[str, Any]], size: int = 32
) -> tuple[int, ...]:
    """Select the first rows of the largest equal-Qwen-length bucket."""
    buckets: dict[int, list[int]] = {}
    for index, record in enumerate(records):
        buckets.setdefault(len(record["input_ids"]), []).append(index)
    eligible = [(len(indices), length, indices) for length, indices in buckets.items()]
    if not eligible:
        raise ValueError("Cannot select a conditioning cohort from no records")
    _, _, indices = max(eligible, key=lambda item: (item[0], -item[1]))
    if len(indices) < int(size):
        raise ValueError(
            f"Largest equal-length bucket has {len(indices)} rows, needs {size}"
        )
    return tuple(indices[: int(size)])


def _packed(values: Tensor, valid: Tensor, maximum: int, fill: int) -> Tensor:
    packed = values.new_full((values.shape[0], maximum), fill)
    positions = valid.long().cumsum(dim=1) - 1
    rows = torch.arange(values.shape[0], device=values.device).unsqueeze(1).expand_as(values)
    packed[rows[valid], positions[valid]] = values[valid]
    return packed


def _collate_records(collator, records, device) -> dict[str, Any]:
    batch = collator(records)
    return {
        key: value.to(device) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


@torch.no_grad()
def _project_records(model, records, collator, batch_size: int, device) -> Tensor:
    codes = []
    for start in range(0, len(records), int(batch_size)):
        batch = _collate_records(collator, records[start : start + batch_size], device)
        codes.append(
            model.project(
                model.encode(
                    batch["encoder_input_ids"],
                    batch["encoder_attention_mask"],
                )
            )
        )
    return torch.cat(codes)


@torch.no_grad()
def evaluate_profile_reconstruction(
    model,
    records: Sequence[Mapping[str, Any]],
    collator,
    *,
    batch_size: int = 32,
    conditioning_indices: Sequence[int] | None = None,
    include_conditioning: bool = True,
) -> ProfileReconstructionEvaluation:
    """Evaluate loss, structural accuracy, conditioning, and retrieval margins."""
    if not records:
        raise ValueError("Profile evaluation requires records")
    model.eval()
    device = next(model.parameters()).device
    predictions: list[tuple[int, ...]] = []
    total_loss = 0.0
    token_total = token_correct = 0
    key_total = key_correct = 0
    value_total = value_correct = 0
    eos_correct = 0
    full_exact = value_exact = 0
    field_totals = [0] * len(PROFILE_KEYS)
    field_correct = [0] * len(PROFILE_KEYS)

    codes = _project_records(model, records, collator, batch_size, device)
    for start in range(0, len(records), int(batch_size)):
        local_records = records[start : start + batch_size]
        batch = _collate_records(collator, local_records, device)
        valid = batch["attention_mask"].bool()
        lengths = valid.sum(dim=1)
        decoded = model.decode(codes[start : start + len(local_records)], lengths)
        maximum = decoded.target_logits.shape[1]
        targets = _packed(batch["input_ids"], valid, maximum, -100)
        roles = _packed(batch["profile_token_roles"], valid, maximum, 0)
        fields = _packed(batch["profile_field_ids"], valid, maximum, -1)
        logits = decoded.target_logits.float()
        predicted = logits.argmax(dim=-1)
        target_valid = targets.ne(-100)
        correct = predicted.eq(targets)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(targets)
        total_loss += float(losses[target_valid].sum())
        token_total += int(target_valid.sum())
        token_correct += int((correct & target_valid).sum())
        key_mask = target_valid & roles.eq(PROFILE_TOKEN_ROLE_KEY)
        value_mask = target_valid & roles.eq(PROFILE_TOKEN_ROLE_VALUE)
        key_total += int(key_mask.sum())
        key_correct += int((correct & key_mask).sum())
        value_total += int(value_mask.sum())
        value_correct += int((correct & value_mask).sum())
        full_exact += int((correct | ~target_valid).all(dim=1).sum())
        value_exact += int((correct | ~value_mask).all(dim=1).sum())
        eos_correct += int(
            correct.gather(1, (lengths - 1).unsqueeze(1)).sum()
        )
        for field_id in range(len(PROFILE_KEYS)):
            mask = value_mask & fields.eq(field_id)
            field_totals[field_id] += int(mask.sum())
            field_correct[field_id] += int((correct & mask).sum())
        for row, length in enumerate(lengths.tolist()):
            predictions.append(
                tuple(int(value) for value in predicted[row, :length].cpu().tolist())
            )

    count = len(records)
    metrics: dict[str, float | int | bool] = {
        "loss": total_loss / token_total,
        "overall_accuracy": token_correct / token_total,
        "key_accuracy": key_correct / key_total,
        "value_accuracy": value_correct / value_total,
        "full_exact_rate": full_exact / count,
        "full_exact_count": full_exact,
        "value_exact_rate": value_exact / count,
        "value_exact_count": value_exact,
        "eos_accuracy": eos_correct / count,
        "profiles": count,
        "tokens": token_total,
    }
    for name, correct, total in zip(
        PROFILE_KEYS, field_correct, field_totals, strict=True
    ):
        if total:
            metrics[f"field_value_accuracy/{name}"] = correct / total

    permutation = torch.roll(torch.arange(count, device=device), shifts=1)
    shuffled_loss = 0.0
    shuffled_correct = shuffled_tokens = 0
    for start in range(0, count, int(batch_size)):
        local_records = records[start : start + batch_size]
        batch = _collate_records(collator, local_records, device)
        valid = batch["attention_mask"].bool()
        lengths = valid.sum(dim=1)
        shuffled_codes = codes[permutation[start : start + len(local_records)]]
        logits = model.decode(shuffled_codes, lengths).target_logits.float()
        targets = _packed(batch["input_ids"], valid, logits.shape[1], -100)
        mask = targets.ne(-100)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(targets)
        shuffled_loss += float(losses[mask].sum())
        shuffled_correct += int((logits.argmax(-1).eq(targets) & mask).sum())
        shuffled_tokens += int(mask.sum())
    shuffled_mean_loss = shuffled_loss / shuffled_tokens
    shuffled_accuracy = shuffled_correct / shuffled_tokens
    metrics.update(
        {
            "shuffled_loss": shuffled_mean_loss,
            "shuffled_loss_increase": shuffled_mean_loss - float(metrics["loss"]),
            "shuffled_accuracy": shuffled_accuracy,
            "shuffled_accuracy_decrease": float(metrics["overall_accuracy"])
            - shuffled_accuracy,
        }
    )

    if not include_conditioning:
        return ProfileReconstructionEvaluation(
            metrics=metrics,
            predictions=tuple(predictions),
            conditioning_matrix=None,
        )

    selected = tuple(
        conditioning_indices
        if conditioning_indices is not None
        else largest_equal_length_cohort(records, 32)
    )
    if len(selected) != 32:
        raise ValueError("Conditioning evaluation must use exactly 32 profiles")
    conditioning_records = [records[index] for index in selected]
    lengths = {len(record["input_ids"]) for record in conditioning_records}
    if len(lengths) != 1:
        raise ValueError("Conditioning cohort must have equal Qwen target lengths")
    target_batch = _collate_records(collator, conditioning_records, device)
    target_valid = target_batch["attention_mask"].bool()
    target_values = target_batch["profile_token_roles"].eq(
        PROFILE_TOKEN_ROLE_VALUE
    ) & target_valid
    target_ids = target_batch["input_ids"]
    selected_codes = codes[torch.tensor(selected, device=device)]
    matrix_rows = []
    for code in selected_codes:
        repeated = code.unsqueeze(0).expand(32, *code.shape)
        logits = model.decode(
            repeated, target_valid.sum(dim=1)
        ).target_logits.float()
        packed_targets = _packed(target_ids, target_valid, logits.shape[1], -100)
        packed_values = _packed(target_values.long(), target_valid, logits.shape[1], 0).bool()
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            packed_targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(packed_targets)
        matrix_rows.append(
            (losses * packed_values).sum(dim=1)
            / packed_values.sum(dim=1).clamp_min(1)
        )
    matrix = torch.stack(matrix_rows)
    diagonal = matrix.diagonal()
    off_diagonal = matrix.masked_fill(
        torch.eye(32, dtype=torch.bool, device=device), float("inf")
    )
    margins = off_diagonal.min(dim=1).values - diagonal
    metrics.update(
        {
            "cross_loss_retrieval_accuracy": float(
                matrix.argmin(dim=1).eq(torch.arange(32, device=device)).float().mean()
            ),
            "cross_loss_minimum_margin": float(margins.min()),
            "cross_loss_mean_margin": float(margins.mean()),
            "cross_loss_strict_diagonal": bool(margins.gt(0).all()),
        }
    )
    return ProfileReconstructionEvaluation(
        metrics=metrics,
        predictions=tuple(predictions),
        conditioning_matrix=matrix.cpu(),
    )
