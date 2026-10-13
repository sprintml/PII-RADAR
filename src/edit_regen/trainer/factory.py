"""Trainer construction helpers for Edit ReGen."""

from dataclasses import replace
from typing import TypeVar

from transformers import Trainer

from src.edit_regen.data import DataMode, build_data_bundle

from .callbacks import DatasetEpochCallback, StopAtStepCallback, use_compact_console_logging
from .profile_conditioned_regen import ProfileConditionedReGenTrainer
from .profile_lm import ProfileLMTrainer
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
    eval_dataset=None,
) -> _TrainerT:
    # The text-conditioned ReGen reads the profile as tokens of the row; its
    # caches are built that way and no other model may read them.
    profile_prefix = bool(getattr(model, "profile_prefix", False))
    bundle = build_data_bundle(
        data_args=data_args,
        tokenizer=tokenizer,
        mode=data_mode,
        # The model already validated and resolved this from config; reading it
        # back keeps one source of truth for the cache capacity check.
        upsample_factor=getattr(model, "upsample_factor", None),
        profile_prefix=profile_prefix,
        prefix_profiles=int(getattr(model, "prefix_profiles", 1)),
    )
    trainer = trainer_class(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=bundle.dataset,
        eval_dataset=eval_dataset,
        data_collator=bundle.collator,
        callbacks=[
            DatasetEpochCallback(),
            *(
                [StopAtStepCallback(training_args.stop_at_step)]
                if getattr(training_args, "stop_at_step", None)
                else []
            ),
        ],
        **(trainer_kwargs or {}),
    )
    if data_mode is DataMode.PROFILE_CONDITIONED_REGEN:
        # The Hugging Face evaluation loop cannot score this objective, so the
        # recipe's own detection validation is what selects its checkpoint.
        _attach_replacement_validation(
            trainer,
            data_args=data_args,
            training_args=training_args,
            model=model,
            tokenizer=tokenizer,
        )
    use_compact_console_logging(trainer)
    return trainer


def _attach_replacement_validation(trainer, *, data_args, training_args, model, tokenizer):
    """Attach the recipe's in-loop detection validation over the paired split.

    It scores the gate on the benchmark and selects the checkpoint; the paired
    split feeds the CTC diagnostic reported beside it.
    """
    from src.edit_regen.trainer.replacement_callbacks import ReplacementValidationCallback

    if data_args.eval_tasks is None:
        raise ValueError(
            "The replacement recipe validates on its paired split; set "
            "data.eval_tasks (data/conditioned=templates_en does)"
        )
    def held_out(tasks):
        return build_data_bundle(
            data_args=replace(data_args, tasks=tasks, is_test=True),
            tokenizer=tokenizer,
            mode=DataMode.PROFILE_CONDITIONED_REGEN,
            upsample_factor=model.upsample_factor,
            profile_prefix=bool(getattr(model, "profile_prefix", False)),
            prefix_profiles=int(getattr(model, "prefix_profiles", 1)),
        ).dataset

    ip_tasks = getattr(data_args, "ip_eval_tasks", None)
    callback = ReplacementValidationCallback(
        data_args,
        paired_dataset=held_out(data_args.eval_tasks),
        ip_dataset=None if ip_tasks is None else held_out(ip_tasks),
        every=int(training_args.replacement_eval_steps),
        samples=int(training_args.replacement_eval_samples),
        replacement=bool(training_args.lambda_token),
    )
    callback.trainer = trainer
    trainer.add_callback(callback)


def get_trainer(model, tokenizer, data_args, training_args) -> Trainer:
    if training_args.trainer_class == "ReGenTrainer":
        return get_regen_trainer(model, tokenizer, data_args, training_args)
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
        "expected 'Trainer', 'ReGenTrainer', 'ProfileLMTrainer', or "
        "'ProfileConditionedReGenTrainer'."
    )


def _profile_lm_eval_dataset(data_args, tokenizer):
    """The held-out split, capped by ``data.eval_num_samples``.

    Both pool subsets are separate tasks, so the cap applies per subset and the
    cohort keeps the corpus's mixture instead of whichever subset sorts first.
    """
    if not data_args.eval_tasks:
        raise ValueError("ProfileLMTrainer requires data_args.eval_tasks")
    eval_args = replace(data_args, tasks=data_args.eval_tasks, is_test=True)
    return build_data_bundle(
        data_args=eval_args,
        tokenizer=tokenizer,
        mode=DataMode.TEXT,
        num_samples=data_args.eval_num_samples,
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
            "trainable group (model/trainable=loras_copy_gate)."
        )
    gate_supervised = bool(training_args.lambda_copy) or bool(training_args.lambda_edit)
    if not gate_supervised and "copy_gate" in tuple(model.trainable_components):
        # The gate stays graph-connected through the zero-weighted terms, so it
        # would not hang DDP -- it would receive exact-zero gradients, sit in
        # the optimizer untouched, and be recorded as a trained component.
        raise ValueError(
            "lambda_copy=0 and lambda_edit=0 send the copy gate no supervision, so "
            "a trainable copy_gate would only be recorded as trained. Select a "
            "trainable group without it."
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
        },
    )
