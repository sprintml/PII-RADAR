"""Trainer construction helpers for Edit ReGen."""

import hashlib
from dataclasses import replace
from typing import TypeVar

from transformers import Trainer
from torch.utils.data import ConcatDataset, Subset

from src.edit_regen.data import DataMode, build_data_bundle

from .callbacks import DatasetEpochCallback, use_compact_console_logging
from .fixed_noise_profile_encoding import FixedNoiseProfileEncodingTrainer
from .profile_encoding import ProfileEncodingTrainer
from .vae_profile_encoding import VAEProfileEncodingTrainer
from .vae_format_verify import VAEFormatVerifyTrainer
from .vae_profile_ddim import VAEProfileDDIMTrainer
from .deterministic_profile_ddim import DeterministicProfileDDIMTrainer
from .profile_conditioned_regen import ProfileConditionedReGenTrainer
from .regen import ReGenTrainer

_TrainerT = TypeVar("_TrainerT", bound=Trainer)


def _stable_hash_subset(dataset, count: int, seed: int):
    """Select a deterministic cohort using cached source indices."""
    count = int(count)
    candidates: list[tuple[str, int]] = []
    if isinstance(dataset, ConcatDataset):
        offset = 0
        for child in dataset.datasets:
            source_indices = getattr(child, "stable_source_indices", None)
            if callable(source_indices):
                values = source_indices()
            else:
                values = tuple(
                    int(child[index]["source_index"])
                    for index in range(len(child))
                )
            for local_index, source_index in enumerate(values):
                digest = hashlib.sha256(
                    f"{int(seed)}:{source_index}".encode("ascii")
                ).hexdigest()
                candidates.append((digest, offset + local_index))
            offset += len(child)
    else:
        for index in range(len(dataset)):
            source_index = int(dataset[index]["source_index"])
            digest = hashlib.sha256(
                f"{int(seed)}:{source_index}".encode("ascii")
            ).hexdigest()
            candidates.append((digest, index))
    if count <= 0 or count > len(candidates):
        raise ValueError(
            f"Requested {count} validation rows from {len(candidates)} candidates"
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    return Subset(dataset, [index for _, index in candidates[:count]])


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
            DataMode.REPLACEMENT_REGEN,
            DataMode.VAE_PROFILE_DDIM,
        }
        else None
    )
    bundle = build_data_bundle(
        data_args=data_args,
        tokenizer=tokenizer,
        mode=data_mode,
        encoder_tokenizer=encoder_tokenizer,
        # The model already validated and resolved these from config; reading
        # them back keeps one source of truth for the canvas width.
        replacement_objective=getattr(model, "replacement_objective", None),
        replacement_canvas_slots=getattr(model, "replacement_canvas_slots", 64),
    )
    eval_dataset = None
    if data_mode is DataMode.VAE_PROFILE_DDIM:
        if data_args.eval_tasks is None:
            raise ValueError("VAEProfileDDIMTrainer requires data_args.eval_tasks")
        eval_args = replace(
            data_args,
            tasks=data_args.eval_tasks,
            num_samples=None,
            is_test=True,
        )
        full_eval_dataset = build_data_bundle(
            data_args=eval_args,
            tokenizer=tokenizer,
            mode=data_mode,
            encoder_tokenizer=encoder_tokenizer,
        ).dataset
        eval_dataset = _stable_hash_subset(
            full_eval_dataset,
            int(data_args.eval_num_samples or training_args.ddim_validation_samples),
            int(training_args.ddim_validation_seed),
        )
    trainer = trainer_class(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=bundle.dataset,
        eval_dataset=eval_dataset,
        data_collator=bundle.collator,
        callbacks=[DatasetEpochCallback()],
        **(trainer_kwargs or {}),
    )
    if data_mode is DataMode.REPLACEMENT_REGEN:
        # The Hugging Face evaluation loop cannot score this objective, so the
        # recipe's own detection validation is what selects its checkpoint.
        # Attaching it here is what makes the recipe complete under
        # bash_scripts/train.bash rather than only under a campaign wrapper.
        _attach_replacement_validation(
            trainer,
            data_args=data_args,
            training_args=training_args,
            encoder_tokenizer=encoder_tokenizer,
            model=model,
            tokenizer=tokenizer,
        )
    use_compact_console_logging(trainer)
    return trainer


def _attach_replacement_validation(
    trainer, *, data_args, training_args, encoder_tokenizer, model, tokenizer
):
    """Validate detection on the paired split and select the saved checkpoint."""
    from src.edit_regen.trainer.replacement_callbacks import (
        ReplacementValidationCallback,
    )

    if data_args.eval_tasks is None:
        raise ValueError(
            "The replacement recipe validates on its paired split; set "
            "data.eval_tasks (data/conditioned=natural_500k does)"
        )
    paired_args = replace(
        data_args, tasks=data_args.eval_tasks, num_samples=None, is_test=True
    )
    paired = build_data_bundle(
        data_args=paired_args,
        tokenizer=tokenizer,
        mode=DataMode.REPLACEMENT_REGEN,
        encoder_tokenizer=encoder_tokenizer,
        replacement_objective=model.replacement_objective,
        replacement_canvas_slots=model.replacement_canvas_slots,
    ).dataset
    callback = ReplacementValidationCallback(
        data_args,
        paired_dataset=paired,
        every=int(training_args.replacement_eval_steps),
        samples=int(training_args.replacement_eval_samples),
        stop_on_collapse=bool(training_args.stop_on_collapse),
    )
    callback.trainer = trainer
    trainer.add_callback(callback)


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
    if training_args.trainer_class == "VAEFormatVerifyTrainer":
        return get_vae_format_verify_trainer(
            model,
            tokenizer,
            data_args,
            training_args,
        )
    if training_args.trainer_class == "VAEProfileDDIMTrainer":
        return get_vae_profile_ddim_trainer(
            model,
            tokenizer,
            data_args,
            training_args,
        )
    if training_args.trainer_class == "DeterministicProfileDDIMTrainer":
        return get_deterministic_profile_ddim_trainer(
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
        "'VAEProfileEncodingTrainer', 'VAEFormatVerifyTrainer', "
        "'VAEProfileDDIMTrainer', "
        "'DeterministicProfileDDIMTrainer', "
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


def get_vae_format_verify_trainer(
    model,
    tokenizer,
    data_args,
    training_args,
) -> VAEFormatVerifyTrainer:
    return _get_trainer(
        VAEFormatVerifyTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        data_mode=DataMode.PROFILE_RECONSTRUCTION,
    )


def get_vae_profile_ddim_trainer(
    model,
    tokenizer,
    data_args,
    training_args,
) -> VAEProfileDDIMTrainer:
    return _get_trainer(
        VAEProfileDDIMTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        data_mode=DataMode.VAE_PROFILE_DDIM,
    )


def get_deterministic_profile_ddim_trainer(
    model,
    tokenizer,
    data_args,
    training_args,
) -> DeterministicProfileDDIMTrainer:
    return _get_trainer(
        DeterministicProfileDDIMTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        data_mode=DataMode.VAE_PROFILE_DDIM,
    )


def get_profile_conditioned_regen_trainer(
    model,
    tokenizer,
    data_args,
    training_args,
) -> ProfileConditionedReGenTrainer:
    # A configured replacement objective changes the sample contract, not the
    # trainer: replacement targets ride alongside the padded tensors instead of
    # in the labels, so the collation mode differs and the loss composition
    # does not.
    data_mode = (
        DataMode.REPLACEMENT_REGEN
        if getattr(model, "replacement_objective", None) is not None
        else DataMode.PROFILE_CONDITIONED_REGEN
    )
    return _get_trainer(
        ProfileConditionedReGenTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        data_mode=data_mode,
        trainer_kwargs={
            "lambda_copy": training_args.lambda_copy,
            "lambda_edit": training_args.lambda_edit,
            "lambda_token": training_args.lambda_token,
            "field_balanced_replacement_loss": getattr(
                training_args, "field_balanced_replacement_loss", False
            ),
        },
    )
