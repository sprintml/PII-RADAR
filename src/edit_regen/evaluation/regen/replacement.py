"""Replacement-side diagnostics for the single-pass CTC objective.

The gold-span diagnostic isolates *replacement* learning by decoding the true
edit spans from one pass, so a weak gate cannot mask a working decoder or vice
versa. End-to-end scoring lives in the paired evaluation, which drives
``ProfileConditionedQwen3RegenLM.generate`` instead.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.edit_regen.models.regen import collapse_ctc

from .gate import MODEL_INPUT_KEYS


def token_edit_distance(predicted: Sequence[int], target: Sequence[int]) -> int:
    """Exact Levenshtein distance with O(min(lengths)) auxiliary memory."""
    if len(predicted) < len(target):
        predicted, target = target, predicted
    previous = list(range(len(target) + 1))
    for i, token in enumerate(predicted, 1):
        current = [i]
        for j, reference in enumerate(target, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (token != reference)))
        previous = current
    return previous[-1]


@torch.inference_mode()
def evaluate_gold_span_replacement(*, model, dataset, collator, device,
                                   num_samples=32, batch_size=8):
    """Diagnose replacement learning given GOLD spans, separate from end-to-end eval."""
    from torch.utils.data import Subset

    blank_token_id = int(model.slot_token_id)
    data = Subset(dataset, range(min(num_samples, len(dataset))))
    was_training = model.training
    model.eval()
    counts = dict(spans=0, empty_spans=0, exact_spans=0, blank_slots=0,
                  slots=0, target_tokens=0, output_tokens=0, edit_distance=0)
    examples = []
    try:
        for batch in DataLoader(data, batch_size=batch_size, collate_fn=collator):
            inputs = {k: v.to(device) for k, v in batch.items() if k in MODEL_INPUT_KEYS}
            hidden = model.forward_backbone(**inputs)
            unembedding = model.get_output_embeddings()
            for row, spans in enumerate(batch["edit_spans"]):
                for span in spans:
                    start, end = model.span_bounds(
                        inputs["attention_mask"][row], int(span["source_start"]), int(span["source_end"])
                    )
                    frames = model.expand_frames(hidden[row, start:end])
                    slots = unembedding(frames).argmax(-1).tolist()
                    output = collapse_ctc(slots, blank_token_id)
                    target = list(span["target_ids"])
                    counts["spans"] += 1
                    counts["empty_spans"] += not output
                    counts["exact_spans"] += output == target
                    counts["blank_slots"] += slots.count(blank_token_id)
                    counts["slots"] += len(slots)
                    counts["target_tokens"] += len(target)
                    counts["output_tokens"] += len(output)
                    counts["edit_distance"] += token_edit_distance(output, target)
                    if len(examples) < 8:
                        examples.append({"type": span["pii_type"],
                                         "target": collator.tokenizer.decode(target),
                                         "prediction": collator.tokenizer.decode(output)})
    finally:
        model.train(was_training)
    return {"scope": "gold-span-replacement-diagnostic", **counts,
            "empty_span_fraction": counts["empty_spans"] / max(counts["spans"], 1),
            "exact_span_rate": counts["exact_spans"] / max(counts["spans"], 1),
            "blank_fraction": counts["blank_slots"] / max(counts["slots"], 1),
            "output_target_length_ratio": counts["output_tokens"] / max(counts["target_tokens"], 1),
            "token_error_rate": counts["edit_distance"] / max(counts["target_tokens"], 1),
            "examples": examples}


def replacement_decoder_metadata(*, model) -> dict[str, Any]:
    """Describe the decoder ``generate`` uses: greedy CTC over a span's expanded frames."""
    return {
        "objective": "single-pass-expanded-ctc-v1",
        "upsample_factor": int(model.upsample_factor),
        "decoder_identity": "greedy_ctc_collapse_repeats_then_remove_blank_v1",
        "preserves_consecutive_repeated_tokens": False,
        "special_token_role": "ctc_blank",
        "special_token_id": int(model.slot_token_id),
    }


def resolve_replacement_configuration(
    *, model, checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Honor a checkpoint's objective sidecar and reject a mismatched model."""
    from src.edit_regen.evaluation.regen.configured import _file_sha256

    decoder = replacement_decoder_metadata(model=model)
    sidecar = None
    if checkpoint_path is not None:
        checkpoint = Path(checkpoint_path)
        directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
        candidate = directory / "replacement_objective.json"
        if candidate.exists():
            sidecar = candidate
    if sidecar is None:
        return {**decoder, "objective_sidecar": None}

    saved = json.loads(sidecar.read_text())
    if saved.get("objective") != decoder["objective"]:
        raise ValueError(f"Checkpoint sidecar {sidecar} records a different objective")
    if saved.get("upsample_factor") != decoder["upsample_factor"]:
        raise ValueError("Model upsample_factor differs from checkpoint sidecar")
    if saved.get("blank_token_id") != decoder["special_token_id"]:
        raise ValueError("Model blank_token_id differs from checkpoint sidecar")
    return {
        **decoder,
        "objective_sidecar": str(sidecar.resolve()),
        "objective_sidecar_sha256": _file_sha256(sidecar),
    }


@torch.inference_mode()
def evaluate_regeneration_model(
    *, model, dataset, collator, device, copy_threshold: float = 0.5,
    batch_size: int = 8, num_samples: int | None = 256,
) -> dict[str, Any]:
    """Score actual unequal-length complete targets on a paired holdout.

    Source labels and edit_spans are never supplied to generation. EOS, when
    present in target_input_ids, remains part of the exact target sequence.
    """
    from torch.utils.data import Subset

    decoder = replacement_decoder_metadata(model=model)
    if num_samples is not None:
        dataset = Subset(dataset, range(min(len(dataset), num_samples)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    was_training = model.training
    model.eval()
    counts = {
        "sample_count": 0, "story_exact_match": 0, "token_edit_distance": 0,
        "target_token_count": 0, "predicted_token_count": 0,
        "source_target_length_mismatch_count": 0,
    }
    examples = []
    try:
        for batch in loader:
            inputs = {
                k: v.to(device) for k, v in batch.items() if k in MODEL_INPUT_KEYS
            }
            predicted = model.generate(**inputs, copy_threshold=copy_threshold).sequences
            references = batch["other_fields"]["target_input_ids"]
            if len(predicted) != len(references):
                raise ValueError(
                    "Regeneration must return one prediction per reference"
                )
            source_lengths = inputs["attention_mask"].sum(dim=1).tolist()
            for p, t, source_len in zip(
                predicted, references, source_lengths, strict=True
            ):
                p, t = list(map(int, p)), list(map(int, t))
                distance = token_edit_distance(p, t)
                counts["sample_count"] += 1
                counts["story_exact_match"] += p == t
                counts["token_edit_distance"] += distance
                counts["target_token_count"] += len(t)
                counts["predicted_token_count"] += len(p)
                counts["source_target_length_mismatch_count"] += source_len != len(t)
                if len(examples) < 6:
                    examples.append({
                        "prediction": collator.tokenizer.decode(p),
                        "target": collator.tokenizer.decode(t),
                        "token_edit_distance": distance,
                    })
    finally:
        model.train(was_training)
    if not counts["sample_count"] or not counts["target_token_count"]:
        raise ValueError(
            "Regeneration evaluation requires nonempty examples and targets"
        )
    return {
        **counts, **decoder, "copy_threshold": float(copy_threshold),
        "story_exact_match_rate": counts["story_exact_match"] / counts["sample_count"],
        "token_error_rate": (
            counts["token_edit_distance"] / counts["target_token_count"]
        ),
        "examples": examples,
    }


__all__ = [
    "evaluate_gold_span_replacement",
    "evaluate_regeneration_model",
    "replacement_decoder_metadata",
    "resolve_replacement_configuration",
    "token_edit_distance",
]
