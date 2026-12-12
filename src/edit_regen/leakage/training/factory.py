"""Trainer construction for the leakage target / reference models."""

from __future__ import annotations

from transformers import Trainer

from .callbacks import FullModelEpochCheckpointCallback
from .text_config import infer_model_max_length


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


def get_trainer(model, tokenizer, data_args, training_args) -> Trainer:
    """Build the datasets of ``data_args.tasks`` and a Trainer over them."""
    # Imported here: the data package imports this package's collator.
    from src.edit_regen.leakage.data import get_dataset_and_collator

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


__all__ = ["TextTrainer", "get_trainer"]
