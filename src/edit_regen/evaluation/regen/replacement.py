"""Replacement-side diagnostics for the two-pass span objective.

The gold-span diagnostic isolates *replacement* learning by handing the model
the true edit spans, so a weak gate cannot mask a working decoder or vice
versa. End-to-end scoring lives in the paired evaluation, which drives
:func:`~src.edit_regen.models.replacement_canvas.regenerate` instead.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.edit_regen.models.replacement_canvas import decode_span, make_canvas, pad_rows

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
    from torch.utils.data import DataLoader, Subset

    objective = model.replacement_objective
    if objective is None:
        raise ValueError(
            "The gold-span replacement diagnostic requires a replacement "
            "objective; the model is configured for the aligned-CE path"
        )
    canvas_slots = model.replacement_canvas_slots
    slot_token_id = model.replacement_slot_token_id
    data = Subset(dataset, range(min(num_samples, len(dataset))))
    was_training = model.training
    model.eval()
    counts = dict(spans=0, empty_spans=0, exact_spans=0, blank_slots=0,
                  slots=0, target_tokens=0, output_tokens=0, edit_distance=0)
    examples = []
    try:
        for batch in DataLoader(data, batch_size=batch_size, collate_fn=collator):
            canvas_rows, intervals = [], []
            for ids, mask, spans in zip(batch["input_ids"], batch["attention_mask"],
                                        batch["edit_spans"], strict=True):
                canvas, locations = make_canvas(ids[mask.bool()].tolist(), spans,
                    canvas_slots=canvas_slots, slot_token_id=slot_token_id)
                canvas_rows.append(canvas)
                intervals.append(locations)
            ids, mask = pad_rows(canvas_rows, slot_token_id, device)
            hidden = model.forward_backbone(input_ids=ids, attention_mask=mask,
                encoder_input_ids=batch["encoder_input_ids"].to(device),
                encoder_attention_mask=batch["encoder_attention_mask"].to(device))
            for row, spans in enumerate(batch["edit_spans"]):
                for span, (start, end) in zip(spans, intervals[row], strict=True):
                    slots = model.get_output_embeddings()(hidden[row, start:end]).argmax(-1).tolist()
                    output = decode_span(slots, slot_token_id, objective)
                    target = list(span["target_ids"])
                    counts["spans"] += 1
                    counts["empty_spans"] += not output
                    counts["exact_spans"] += output == target
                    counts["blank_slots"] += slots.count(slot_token_id)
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
    return {"scope": "gold-span-replacement-diagnostic", "replacement_objective": objective, **counts,
            "empty_span_fraction": counts["empty_spans"] / max(counts["spans"], 1),
            "exact_span_rate": counts["exact_spans"] / max(counts["spans"], 1),
            "blank_fraction": counts["blank_slots"] / max(counts["slots"], 1),
            "output_target_length_ratio": counts["output_tokens"] / max(counts["target_tokens"], 1),
            "token_error_rate": counts["edit_distance"] / max(counts["target_tokens"], 1),
            "examples": examples}


def replacement_decoder_metadata(
    *, model, replacement_objective: str | None = None,
    blank_token_id: int | None = None,
) -> dict[str, Any]:
    """Resolve the same decoder :func:`regenerate` will use, and describe it.

    Checkpoint weights alone do not identify the objective, so an explicit
    value wins over the model's configuration. A model configured for aligned
    CE has no span decoder at all, and says so rather than guessing.
    """
    objective = replacement_objective
    source = "explicit"
    if objective is None:
        objective = getattr(model, "replacement_objective", None)
        source = "model_configuration"
    if objective is None:
        raise ValueError(
            "This checkpoint is configured for the aligned-CE objective, which "
            "has no span decoder. Pass replacement_objective explicitly, or "
            "evaluate it with evaluation.phase=regen."
        )
    if objective not in {"ce", "ctc"}:
        raise ValueError("replacement_objective must be 'ce' or 'ctc'")
    if blank_token_id is None:
        blank_token_id = getattr(model, "replacement_slot_token_id", None)
    return {
        "replacement_objective": objective,
        "replacement_objective_source": source,
        "decoder_identity": (
            "parallel_slot_argmax_stop_at_first_pad_v1" if objective == "ce"
            else "greedy_ctc_collapse_repeats_then_remove_blank_v1"
        ),
        "preserves_consecutive_repeated_tokens": objective == "ce",
        "special_token_role": "stop" if objective == "ce" else "ctc_blank",
        "special_token_id": None if blank_token_id is None else int(blank_token_id),
    }


def resolve_replacement_configuration(
    *, model, checkpoint_path: str | Path | None = None,
    replacement_objective: str | None = None, canvas_slots: int = 64,
    blank_token_id: int | None = None,
) -> dict[str, Any]:
    """Honor a checkpoint's objective sidecar and reject mismatched decoding.

    The sidecar keys are the on-disk contract recorded beside already-trained
    checkpoints, so they are read verbatim even though the model attributes
    they describe were renamed.
    """
    from src.edit_regen.evaluation.regen.configured import _file_sha256

    if canvas_slots < 1:
        raise ValueError("canvas_slots must be positive")
    sidecar = None
    if checkpoint_path is not None:
        checkpoint = Path(checkpoint_path)
        directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
        candidate = directory / "replacement_objective.json"
        if candidate.exists():
            sidecar = candidate
    if sidecar is None:
        return {
            **replacement_decoder_metadata(
                model=model, replacement_objective=replacement_objective,
                blank_token_id=blank_token_id,
            ),
            "canvas_slots": canvas_slots,
            "objective_sidecar": None,
        }

    saved = json.loads(sidecar.read_text())
    objective = saved.get("replacement_objective")
    if objective not in {"ce", "ctc"}:
        raise ValueError(f"Invalid replacement_objective in {sidecar}")
    if replacement_objective is not None and replacement_objective != objective:
        raise ValueError("Explicit replacement objective differs from checkpoint sidecar")
    if saved.get("canvas_slots") != canvas_slots:
        raise ValueError("Evaluation canvas_slots differs from checkpoint sidecar")
    saved_blank = saved.get("blank_token_id")
    if not isinstance(saved_blank, int) or isinstance(saved_blank, bool) or saved_blank < 0:
        raise ValueError("Checkpoint sidecar requires an existing blank_token_id")
    if blank_token_id is not None and blank_token_id != saved_blank:
        raise ValueError("Evaluation blank_token_id differs from checkpoint sidecar")
    expected_decoder = (
        "prefix-until-pad-stop" if objective == "ce" else "greedy-ctc-collapse"
    )
    if (
        saved.get("objective") != f"two-pass-span-{objective}-v1"
        or saved.get("decoder") != expected_decoder
    ):
        raise ValueError("Checkpoint sidecar objective and decoder are inconsistent")
    return {
        **replacement_decoder_metadata(
            model=model, replacement_objective=objective, blank_token_id=saved_blank
        ),
        "replacement_objective_source": "checkpoint_sidecar",
        "canvas_slots": canvas_slots,
        "objective_sidecar": str(sidecar.resolve()),
        "objective_sidecar_sha256": _file_sha256(sidecar),
    }


@torch.inference_mode()
def evaluate_regeneration_model(
    *, model, dataset, collator, device, regenerate: Callable,
    generation_kwargs: dict[str, Any] | None = None,
    replacement_objective: str | None = None,
    batch_size: int = 8, num_samples: int | None = 256,
) -> dict[str, Any]:
    """Score actual unequal-length complete targets on a paired holdout.

    ``regenerate`` returns ``(list[list[int]], predicted_source_edit_mask)``.
    Source labels and edit_spans are never supplied to regeneration. EOS, when
    present in target_input_ids, remains part of the exact target sequence.
    """
    from torch.utils.data import Subset

    generation_kwargs = dict(generation_kwargs or {})
    kwarg_objective = generation_kwargs.pop("replacement_objective", None)
    if (
        replacement_objective is not None
        and kwarg_objective is not None
        and replacement_objective != kwarg_objective
    ):
        raise ValueError("Conflicting replacement_objective arguments")
    decoder = replacement_decoder_metadata(
        model=model,
        replacement_objective=(
            replacement_objective if replacement_objective is not None
            else kwarg_objective
        ),
        blank_token_id=generation_kwargs.get("blank_token_id"),
    )
    generation_kwargs["replacement_objective"] = decoder["replacement_objective"]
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
            predicted, _ = regenerate(model=model, **inputs, **generation_kwargs)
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
        **counts, **decoder,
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
