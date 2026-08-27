"""Trainer construction helpers for Edit ReGen."""

from typing import TypeVar

from transformers import Trainer

from src.edit_regen.data import get_dataset_and_collator
from src.edit_regen.text_config import infer_model_max_length

from .callbacks import DatasetEpochCallback
from .regen import ReGenTrainer

_TrainerT = TypeVar("_TrainerT", bound=Trainer)


def _get_trainer(
    trainer_class: type[_TrainerT],
    model,
    tokenizer,
    data_args,
    training_args,
    regen: bool = False,
    trainer_kwargs=None,
) -> _TrainerT:
    effective_model_max_length = infer_model_max_length(
        model=model,
        tokenizer=tokenizer,
        requested_length=training_args.model_max_length,
    )
    if training_args.local_rank in [-1, 0]:
        print(
            f"[edit_regen] Using sequence length cap "
            f"{effective_model_max_length} (requested={training_args.model_max_length})"
        )
    dataset, collator = get_dataset_and_collator(
        data_args=data_args,
        tokenizer=tokenizer,
        model_max_length=effective_model_max_length,
        regen=regen,
    )
    return trainer_class(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        callbacks=[DatasetEpochCallback()],
        **(trainer_kwargs or {}),
    )


def get_trainer(model, tokenizer, data_args, training_args) -> Trainer:
    if training_args.trainer_class == "ReGenTrainer":
        return get_regen_trainer(model, tokenizer, data_args, training_args)
    if training_args.trainer_class != "Trainer":
        raise ValueError(
            f"Unknown text trainer_class={training_args.trainer_class!r}; "
            "expected 'Trainer' or 'ReGenTrainer'."
        )
    return _get_trainer(
        Trainer,
        model,
        tokenizer,
        data_args,
        training_args,
    )


def get_regen_trainer(model, tokenizer, data_args, training_args) -> ReGenTrainer:
    return _get_trainer(
        ReGenTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        regen=True,
        trainer_kwargs={
            "lambda_copy": training_args.lambda_copy,
            "lambda_edit": training_args.lambda_edit,
            "lambda_token": training_args.lambda_token,
        },
    )
