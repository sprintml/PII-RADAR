"""Standalone Edit ReGen training entrypoint."""

from __future__ import annotations

from pathlib import Path

import torch

from src.edit_regen import models
from src.edit_regen.text_config import parse_args
from src.edit_regen.trainer import get_trainer
from src.edit_regen.utils import run_training, set_seed


def save_reloadable_model(trainer, training_args) -> Path | None:
    """Save Hugging Face artifacts plus a full state usable by ReGen loading."""
    if not training_args.should_save:
        return None
    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    model = trainer.accelerator.unwrap_model(trainer.model)
    state_path = output_dir / "regen_state.pt"
    torch.save(
        {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        state_path,
    )
    print(f"Saved reloadable full model state to {state_path}")
    return state_path


def main() -> None:
    set_seed(42)
    model_args, data_args, training_args = parse_args()
    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
    model, tokenizer = models.load_model_and_tokenizer(model_args, training_args)
    model.config.use_cache = False
    if training_args.process_index == 0:
        print(model.config)
    if training_args.process_index == 0 and data_args.reference_idx is not None:
        print(f"REFERENCE MODEL reference_idx={data_args.reference_idx}")
    trainer = get_trainer(model, tokenizer, data_args, training_args)
    run_training(trainer, training_args)
    save_reloadable_model(trainer, training_args)


if __name__ == "__main__":
    main()
