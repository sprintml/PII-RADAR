"""Trainer construction helpers for Edit ReGen."""

from typing import TypeVar

from transformers import Trainer

from src.edit_regen.data import DataMode, build_data_bundle

from .callbacks import DatasetEpochCallback, use_compact_console_logging
from .fixed_noise_profile_encoding import FixedNoiseProfileEncodingTrainer
from .profile_encoding import ProfileEncodingTrainer
from .vae_profile_encoding import VAEProfileEncodingTrainer
from .profile_conditioned_regen import ProfileConditionedReGenTrainer
from .regen import ReGenTrainer

_TrainerT = TypeVar("_TrainerT", bound=Trainer)


def _get_trainer(
    trainer_class: type[_TrainerT],
    model,
    tokenizer,
    data_args,
    training_args,
    data_mode: DataMode = DataMode.TEXT,
    trainer_kwargs=None,
) -> _TrainerT:
    encoder_tokenizer = (
        getattr(model, "encoder_tokenizer", None)
        if data_mode
        in {
            DataMode.PROFILE_RECONSTRUCTION,
            DataMode.PROFILE_CONDITIONED_REGEN,
        }
        else None
    )
    bundle = build_data_bundle(
        data_args=data_args,
        tokenizer=tokenizer,
        mode=data_mode,
        encoder_tokenizer=encoder_tokenizer,
    )
    trainer = trainer_class(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=bundle.dataset,
        data_collator=bundle.collator,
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
    if training_args.trainer_class == "VAEProfileEncodingTrainer":
        return get_vae_profile_encoding_trainer(
            model,
            tokenizer,
            data_args,
            training_args,
        )
    if training_args.trainer_class == "FixedNoiseProfileEncodingTrainer":
        return get_fixed_noise_profile_encoding_trainer(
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
        "expected 'Trainer', 'ReGenTrainer', 'ProfileEncodingTrainer', "
        "'VAEProfileEncodingTrainer', "
        "'FixedNoiseProfileEncodingTrainer', or "
        "'ProfileConditionedReGenTrainer'."
    )


def get_regen_trainer(model, tokenizer, data_args, training_args) -> ReGenTrainer:
    return _get_trainer(
        ReGenTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        data_mode=DataMode.REGEN,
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
        data_mode=DataMode.PROFILE_RECONSTRUCTION,
    )


def get_fixed_noise_profile_encoding_trainer(
    model,
    tokenizer,
    data_args,
    training_args,
) -> FixedNoiseProfileEncodingTrainer:
    return _get_trainer(
        FixedNoiseProfileEncodingTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        data_mode=DataMode.PROFILE_RECONSTRUCTION,
    )


def get_vae_profile_encoding_trainer(
    model,
    tokenizer,
    data_args,
    training_args,
) -> VAEProfileEncodingTrainer:
    return _get_trainer(
        VAEProfileEncodingTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        data_mode=DataMode.PROFILE_RECONSTRUCTION,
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
        data_mode=DataMode.PROFILE_CONDITIONED_REGEN,
        trainer_kwargs={
            "lambda_copy": training_args.lambda_copy,
            "lambda_edit": training_args.lambda_edit,
            "lambda_token": training_args.lambda_token,
        },
    )
