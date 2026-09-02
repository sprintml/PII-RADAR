"""Standalone Edit ReGen training entrypoint."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from src.edit_regen import models
from src.edit_regen.config import (
    decoder_lora_config_from_config,
    parse_args,
    profile_ddim_config_from_config,
    profile_encoder_config_from_config,
    profile_projector_config_from_config,
    profile_qformer_config_from_config,
    profile_vae_config_from_config,
    trainable_components_config_from_config,
)
from src.edit_regen.runtime import (
    run_training,
    save_training_checkpoint,
    set_seed,
)
from src.edit_regen.trainer import get_trainer


def train(config: DictConfig) -> None:
    """Train one fully composed experiment."""
    model_args, data_args, training_args = parse_args(config)
    set_seed(training_args.seed)
    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
    encoder_config = (
        profile_encoder_config_from_config(config)
        if getattr(config, "profile_encoder", None) is not None
        else None
    )
    projector_config = (
        profile_projector_config_from_config(config)
        if getattr(config, "profile_projector", None) is not None
        else None
    )
    qformer_config = (
        profile_qformer_config_from_config(config)
        if getattr(config, "profile_qformer", None) is not None
        else None
    )
    vae_config = (
        profile_vae_config_from_config(config)
        if getattr(config, "profile_vae", None) is not None
        else None
    )
    decoder_lora_config = (
        decoder_lora_config_from_config(config)
        if getattr(config, "decoder_lora", None) is not None
        else None
    )
    trainable_components_config = (
        trainable_components_config_from_config(config)
        if getattr(config, "trainable_components", None) is not None
        else None
    )
    ddim_config = (
        profile_ddim_config_from_config(config)
        if getattr(config, "profile_ddim", None) is not None
        else None
    )
    profile_kwargs = {}
    if (
        encoder_config is not None
        or projector_config is not None
        or vae_config is not None
        or qformer_config is not None
    ):
        profile_kwargs = {
            "profile_encoder_config": encoder_config,
            "profile_projector_config": projector_config,
            "profile_qformer_config": qformer_config,
            "profile_vae_config": vae_config,
            "decoder_lora_config": decoder_lora_config,
            "trainable_components_config": trainable_components_config,
        }
    if ddim_config is not None:
        profile_kwargs["profile_ddim_config"] = ddim_config
    model, tokenizer = models.load_model_and_tokenizer(
        model_args,
        training_args,
        **profile_kwargs,
    )
    model.config.use_cache = False
    if training_args.process_index == 0:
        print(model.config)
    trainer = get_trainer(model, tokenizer, data_args, training_args)
    try:
        run_training(trainer, training_args)
        save_training_checkpoint(trainer, training_args)
    finally:
        trainer.accelerator.end_training()


@hydra.main(version_base="1.3", config_path="../../config/run", config_name="train")
def main(config: DictConfig) -> None:
    train(config)


if __name__ == "__main__":
    main()
