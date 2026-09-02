"""Standalone Edit ReGen training entrypoint."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from src.edit_regen import models
from src.edit_regen.config import component_configs_from_config, parse_args
from src.edit_regen.runtime import (
    run_training,
    save_training_checkpoint,
    set_seed,
)
from src.edit_regen.trainer import get_trainer

# The adapter stack the profile models take together. Any one of the first four
# being selected means the model is a profile model.
_ADAPTER_ARGS = (
    "profile_encoder_config",
    "profile_projector_config",
    "profile_qformer_config",
    "profile_vae_config",
    "decoder_lora_config",
    "trainable_components_config",
)
_ADAPTER_TRIGGERS = _ADAPTER_ARGS[:4]


def train(config: DictConfig) -> None:
    """Train one fully composed experiment."""
    model_args, data_args, training_args = parse_args(config)
    set_seed(training_args.seed)
    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
    components = component_configs_from_config(config)
    profile_kwargs: dict[str, object] = {}
    if any(components[name] is not None for name in _ADAPTER_TRIGGERS):
        profile_kwargs = {name: components[name] for name in _ADAPTER_ARGS}
    if components["profile_ddim_config"] is not None:
        profile_kwargs["profile_ddim_config"] = components["profile_ddim_config"]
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
