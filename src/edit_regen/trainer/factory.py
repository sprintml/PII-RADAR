"""Trainer construction helpers for Edit ReGen."""

from typing import TypeVar

from transformers import Trainer

from src.edit_regen.data import get_dataset_and_collator

from .callbacks import DatasetEpochCallback, use_compact_console_logging
from .profile_encoding import ProfileEncodingTrainer
from .profile_conditioned_regen import ProfileConditionedReGenTrainer
from .regen import ReGenTrainer

_TrainerT = TypeVar("_TrainerT", bound=Trainer)


def _get_trainer(
    trainer_class: type[_TrainerT],
    model,
    tokenizer,
    data_args,
    training_args,
    regen: bool = False,
    profile_encoding: bool = False,
    profile_conditioned_regen: bool = False,
    trainer_kwargs=None,
) -> _TrainerT:
    dataset, collator = get_dataset_and_collator(
        data_args=data_args,
        tokenizer=tokenizer,
        regen=regen,
        profile_encoding=profile_encoding,
        profile_conditioned_regen=profile_conditioned_regen,
        encoder_tokenizer=(
            getattr(model, "encoder_tokenizer", None)
            if profile_encoding or profile_conditioned_regen
            else None
        ),
    )
    trainer = trainer_class(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        callbacks=[DatasetEpochCallback()],
        **(trainer_kwargs or {}),
    )
    use_compact_console_logging(trainer)
    return trainer


def get_trainer(model, tokenizer, data_args, training_args) -> Trainer:
    if training_args.trainer_class == "ReGenTrainer":
        return get_regen_trainer(model, tokenizer, data_args, training_args)
    if training_args.trainer_class == "ProfileEncodingTrainer":
        return get_profile_encoding_trainer(
            model,
            tokenizer,
            data_args,
            training_args,
        )
    if training_args.trainer_class == "ProfileConditionedReGenTrainer":
        return get_profile_conditioned_regen_trainer(
            model,
            tokenizer,
            data_args,
            training_args,
        )
    if training_args.trainer_class == "Trainer":
        return _get_trainer(
            Trainer,
            model,
            tokenizer,
            data_args,
            training_args,
        )
    raise ValueError(
        f"Unknown text trainer_class={training_args.trainer_class!r}; "
        "expected 'Trainer', 'ReGenTrainer', or 'ProfileEncodingTrainer'."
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


def get_profile_encoding_trainer(
    model,
    tokenizer,
    data_args,
    training_args,
) -> ProfileEncodingTrainer:
    return _get_trainer(
        ProfileEncodingTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        regen=False,
        profile_encoding=True,
    )


def get_profile_conditioned_regen_trainer(
    model,
    tokenizer,
    data_args,
    training_args,
) -> ProfileConditionedReGenTrainer:
    return _get_trainer(
        ProfileConditionedReGenTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        profile_conditioned_regen=True,
        trainer_kwargs={
            "lambda_copy": training_args.lambda_copy,
            "lambda_edit": training_args.lambda_edit,
            "lambda_token": training_args.lambda_token,
        },
    )
