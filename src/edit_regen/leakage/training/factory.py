"""Trainer construction for the leakage target / reference models."""

from __future__ import annotations

from typing import Any

from transformers import Trainer

from ..data.factory import get_dataset_and_collator
from .callbacks import FullModelEpochCheckpointCallback
from .text_config import DEFAULT_MODEL_MAX_LENGTH

# Limits at or above this are "no limit" placeholders (tokenizers report ~1e30).
_MODEL_MAX_LENGTH_SENTINEL = 1_000_000


class TextTrainer(Trainer):
    """Plain causal-LM Trainer that keeps the collator's ``other_fields`` out
    of the forward pass (story records the model must not receive)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = {key: value for key, value in inputs.items() if key != "other_fields"}
        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


def _coerce_max_length(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        length = int(value)
    except (TypeError, ValueError):
        return None
    if length <= 0 or length >= _MODEL_MAX_LENGTH_SENTINEL:
        return None
    return length


def infer_model_max_length(
    model: Any,
    tokenizer: Any | None = None,
    requested_length: int | None = None,
) -> int:
    """The requested length capped by the model's and tokenizer's limits.

    ``DEFAULT_MODEL_MAX_LENGTH`` when none of them is known.
    """
    config = getattr(model, "config", None)
    if config is None:
        config = getattr(getattr(model, "module", None), "config", None)

    keys = ("max_position_embeddings", "n_positions", "seq_length", "n_ctx")
    values = [getattr(config, key, None) for key in keys] if config is not None else []
    if tokenizer is not None:
        values.append(tokenizer.model_max_length)
    values.append(requested_length)
    lengths = [length for length in map(_coerce_max_length, values) if length is not None]
    return min(lengths) if lengths else DEFAULT_MODEL_MAX_LENGTH


def get_trainer(model, tokenizer, data_args, training_args) -> Trainer:
    """Build the datasets of ``data_args.tasks`` and a Trainer over them."""
    effective_model_max_length = infer_model_max_length(
        model=model,
        tokenizer=tokenizer,
        requested_length=training_args.model_max_length,
    )
    if training_args.process_index == 0:
        print(
            "[leakage] Using sequence length cap "
            f"{effective_model_max_length} (requested={training_args.model_max_length})"
        )
    dataset, collator = get_dataset_and_collator(
        data_args=data_args,
        tokenizer=tokenizer,
        model_max_length=effective_model_max_length,
    )
    return TextTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        callbacks=[
            FullModelEpochCheckpointCallback(
                training_args.save_full_model_every_epochs,
                training_args.full_model_save_epochs(),
            )
        ],
    )


__all__ = ["TextTrainer", "get_trainer", "infer_model_max_length"]
