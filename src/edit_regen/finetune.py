"""Standalone Edit ReGen training entrypoint."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from src.edit_regen import models
from src.edit_regen.config import parse_args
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
    model, tokenizer = models.load_model_and_tokenizer(model_args, training_args)
    model.config.use_cache = False
    if training_args.process_index == 0:
        print(model.config)
    if training_args.process_index == 0 and data_args.reference_idx is not None:
        print(f"REFERENCE MODEL reference_idx={data_args.reference_idx}")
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
