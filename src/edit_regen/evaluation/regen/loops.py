"""Batch loops that score ReGen copy/edit decisions on one dataset."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.edit_regen.models.losses import label_masks

from .accumulators import CopyEditMetrics, ProfileConditionedMetrics
from .artifacts import ROUTE_MATCHED
from .masks import _pii_type_masks
from .records import per_record_rows, record_identifiers

RecordSink = Callable[[Sequence[Mapping[str, Any]]], None]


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
    record_sink: RecordSink | None = None,
    route: str = ROUTE_MATCHED,
) -> CopyEditMetrics:
    """Evaluate copy/edit decisions produced by ``ProfileConditionedQwen3RegenLM.generate``.

    When ``record_sink`` is supplied it receives one per-record counter row per
    evaluated record, for the artifact directory; the returned metrics are
    unaffected.
    """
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
    seen = 0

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
        predicted_copy = predicted_ids.eq(int(copy_token_id))
        metrics.update(
            predicted_copy=predicted_copy,
            copy_mask=copy_mask,
            edit_mask=edit_mask,
            pii_type_masks=pii_type_masks,
        )
        if record_sink is not None:
            global_rows, record_ids = record_identifiers(
                batch, offset=seen, rows=int(labels.shape[0])
            )
            record_sink(
                per_record_rows(
                    route=route,
                    global_rows=global_rows,
                    record_ids=record_ids,
                    predicted_copy=predicted_copy,
                    copy_mask=copy_mask,
                    edit_mask=edit_mask,
                    pii_type_masks=pii_type_masks,
                )
            )
        seen += int(labels.shape[0])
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
    record_sink: RecordSink | None = None,
    route: str = ROUTE_MATCHED,
) -> ProfileConditionedMetrics:
    """Evaluate conditioned gate decisions and alternative-profile replacement.

    When ``record_sink`` is supplied it receives one per-record counter row per
    evaluated record, for the artifact directory; the returned metrics are
    unaffected.
    """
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
    seen = 0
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
        predicted_copy = predicted_ids.eq(copy_token_id)
        metrics.gate.update(
            predicted_copy=predicted_copy,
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
        if record_sink is not None:
            global_rows, record_ids = record_identifiers(
                batch, offset=seen, rows=int(labels.shape[0])
            )
            record_sink(
                per_record_rows(
                    route=route,
                    global_rows=global_rows,
                    record_ids=record_ids,
                    predicted_copy=predicted_copy,
                    copy_mask=copy_mask,
                    edit_mask=edit_mask,
                    pii_type_masks=pii_type_masks,
                    replacement_correct=correct,
                )
            )
        seen += int(labels.shape[0])
    return metrics


__all__ = ["evaluate_profile_conditioned_regen", "evaluate_regen_copy_gate"]
