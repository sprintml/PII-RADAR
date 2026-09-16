"""Trainer construction helpers for Edit ReGen."""

import hashlib
from dataclasses import replace
from typing import TypeVar

from transformers import Trainer
from torch.utils.data import ConcatDataset, Subset

from src.edit_regen.data import DataMode, build_data_bundle

from .callbacks import DatasetEpochCallback, use_compact_console_logging
from .profile_encoding import ProfileEncodingTrainer
from .vae_profile_encoding import VAEProfileEncodingTrainer
from .vae_profile_ddim import VAEProfileDDIMTrainer
from .deterministic_profile_ddim import DeterministicProfileDDIMTrainer
from .profile_conditioned_regen import ProfileConditionedReGenTrainer
from .profile_lm import ProfileLMTrainer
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
    eval_dataset=None,
) -> _TrainerT:
    encoder_tokenizer = (
        getattr(model, "encoder_tokenizer", None)
        if data_mode
        in {
            DataMode.PROFILE_RECONSTRUCTION,
            DataMode.PROFILE_CONDITIONED_REGEN,
            DataMode.VAE_PROFILE_DDIM,
        }
        else None
    )
    # The text-conditioned ReGen reads the profile as tokens of the row; its
    # caches are built that way and no other model may read them.
    profile_prefix = bool(getattr(model, "profile_prefix", False))
    bundle = build_data_bundle(
        data_args=data_args,
        tokenizer=tokenizer,
        mode=data_mode,
        encoder_tokenizer=encoder_tokenizer,
        # The model already validated and resolved this from config; reading it
        # back keeps one source of truth for the cache capacity check.
        upsample_factor=getattr(model, "upsample_factor", None),
        profile_prefix=profile_prefix,
    )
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
    if data_mode is DataMode.PROFILE_CONDITIONED_REGEN:
        # The Hugging Face evaluation loop cannot score this objective, so the
        # recipe's own detection validation is what selects its checkpoint.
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
    """Attach the recipe's in-loop validation over the paired split.

    ``detection`` scores the gate on the benchmark and selects the checkpoint;
    ``warmup`` scores gold-span replacement per field, which is all a run with
    a frozen gate can be judged on.
    """
    from src.edit_regen.trainer.replacement_callbacks import (
        ReplacementValidationCallback,
        ReplacementWarmupValidationCallback,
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
        mode=DataMode.PROFILE_CONDITIONED_REGEN,
        encoder_tokenizer=encoder_tokenizer,
        upsample_factor=model.upsample_factor,
        profile_prefix=bool(getattr(model, "profile_prefix", False)),
    ).dataset
    every = int(training_args.replacement_eval_steps)
    samples = int(training_args.replacement_eval_samples)
    if training_args.replacement_validation == "warmup":
        inventories = training_args.replacement_format_inventories
        if not inventories:
            raise ValueError(
                "replacement_validation=warmup scores format validity against mined "
                "template inventories; set trainer.replacement_format_inventories "
                "(trainer/regen=replacement_warmup does)"
            )
        callback = ReplacementWarmupValidationCallback(
            paired_dataset=paired,
            every=every,
            samples=samples,
            format_inventories=inventories,
        )
    else:
        callback = ReplacementValidationCallback(
            data_args,
            paired_dataset=paired,
            every=every,
            samples=samples,
            replacement=bool(training_args.lambda_token),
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
    if training_args.trainer_class == "ProfileConditionedReGenTrainer":
        return get_profile_conditioned_regen_trainer(
            model,
            tokenizer,
            data_args,
            training_args,
        )
    if training_args.trainer_class == "ProfileLMTrainer":
        return get_profile_lm_trainer(model, tokenizer, data_args, training_args)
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
        "'VAEProfileDDIMTrainer', "
        "'DeterministicProfileDDIMTrainer', "
        "'ProfileLMTrainer', or "
        "'ProfileConditionedReGenTrainer'."
    )


def _profile_lm_eval_dataset(data_args, tokenizer):
    """The held-out split, capped by ``data.eval_num_samples``.

    Both pool subsets are separate tasks, so the cap applies per subset and the
    cohort keeps the corpus's mixture instead of whichever subset sorts first.
    """
    if not data_args.eval_tasks:
        raise ValueError("ProfileLMTrainer requires data_args.eval_tasks")
    eval_args = replace(
        data_args,
        tasks=data_args.eval_tasks,
        num_samples=data_args.eval_num_samples,
        is_test=True,
    )
    return build_data_bundle(
        data_args=eval_args, tokenizer=tokenizer, mode=DataMode.TEXT
    ).dataset


def get_profile_lm_trainer(
    model, tokenizer, data_args, training_args
) -> ProfileLMTrainer:
    """Teacher-forced causal LM, with held-out loss and sampling validation.

    Unlike the ReGen recipes, the Hugging Face evaluation loop *can* score this
    objective -- it is ordinary cross entropy -- so the eval dataset is wired
    up and `eval_loss` comes for free. The sampling cohort is the separate
    question of whether what it writes is a profile at all.
    """
    from src.edit_regen.evaluation.profile_lm import resolve_generation_keys

    from .profile_lm_callbacks import ProfileLMGenerationValidationCallback

    eval_dataset = _profile_lm_eval_dataset(data_args, tokenizer)
    trainer = _get_trainer(
        ProfileLMTrainer,
        model,
        tokenizer,
        data_args,
        training_args,
        data_mode=DataMode.TEXT,
        eval_dataset=eval_dataset,
    )
    callback = ProfileLMGenerationValidationCallback(
        validation_dataset=eval_dataset,
        # From the cache the run actually loaded, not from a fixed list.
        profile_keys=resolve_generation_keys(trainer.train_dataset),
        every=int(training_args.generation_eval_steps),
        samples=int(training_args.generation_eval_samples),
        reference_samples=int(training_args.generation_reference_samples),
        max_new_tokens=int(training_args.generation_max_new_tokens),
        temperature=float(training_args.generation_temperature),
        top_p=float(training_args.generation_top_p),
        top_k=int(training_args.generation_top_k),
        seed=int(training_args.generation_seed),
        format_inventories=training_args.generation_format_inventories,
    )
    callback.trainer = trainer
    trainer.add_callback(callback)
    return trainer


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
    if not training_args.lambda_token and "frame_expand" in tuple(
        model.trainable_components
    ):
        raise ValueError(
            "lambda_token=0 never reads the frames, so frame_expand would be a "
            "trainable parameter that receives no gradient, which "
            "ddp_find_unused_parameters=false refuses. Select a detection "
            "trainable group (model/trainable=loras_copy_gate), as "
            "preset=regen/detection does."
        )
    gate_supervised = bool(training_args.lambda_copy) or bool(training_args.lambda_edit)
    if not gate_supervised and "copy_gate" in tuple(model.trainable_components):
        # The gate stays graph-connected through the zero-weighted terms, so it
        # would not hang DDP -- it would receive exact-zero gradients, sit in
        # the optimizer untouched, and be recorded as a trained component.
        raise ValueError(
            "lambda_copy=0 and lambda_edit=0 send the copy gate no supervision, so "
            "a trainable copy_gate would only be recorded as trained. Select a "
            "replacement-only trainable group (model/trainable=loras_frame_expand), "
            "as preset=regen/replacement_warmup does."
        )
    validation = getattr(training_args, "replacement_validation", "detection")
    if validation == "warmup" and not training_args.lambda_token:
        raise ValueError(
            "replacement_validation=warmup scores the replacements, which "
            "lambda_token=0 never trains"
        )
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
            "replacement_loss_reduction": getattr(
                training_args, "replacement_loss_reduction", "target_tokens"
            ),
        },
    )
