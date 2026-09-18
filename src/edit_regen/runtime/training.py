"""Training-loop execution and checkpoint persistence."""

from __future__ import annotations

from pathlib import Path

from src.edit_regen.models.checkpoints import save_model_checkpoint


def run_training(trainer, training_args) -> None:
    """Run or resume Trainer and persist its state."""
    output_dir = Path(training_args.output_dir)
    has_checkpoint = any(output_dir.glob("checkpoint-*"))
    if has_checkpoint and training_args.resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()
    trainer.model.config.use_cache = True


def save_training_checkpoint(trainer, training_args) -> Path | None:
    """Save the unwrapped trained model using the canonical checkpoint format."""
    if not training_args.should_save:
        return None
    model = trainer.accelerator.unwrap_model(trainer.model)
    checkpoint_path = save_model_checkpoint(model, training_args.output_dir)
    print(f"Saved model checkpoint to {checkpoint_path}")
    # The profile LM writes its objective sidecar beside the final checkpoint.
    finalize = getattr(trainer, "finalize_training_artifacts", None)
    if callable(finalize):
        summary_path = finalize(checkpoint_path)
        print(f"Saved training summary to {summary_path}")
    return checkpoint_path
