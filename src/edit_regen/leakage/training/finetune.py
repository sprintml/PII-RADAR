"""Fine-tune one target / reference LLM of the leakage experiments (Sec. 3).

Ported from multimodal_memorization's ``src/onion_scrub/finetune.py``. One run
trains the model of one ``reference_idx`` on one treatment's Long Stories
(Short) split and writes ``<output_dir>/non_lora_trainables.bin`` (and
``epoch_<k>/non_lora_trainables.bin`` when asked). Launch it through
``bash_scripts/leakage/training/train.bash``, or directly::

    torchrun --standalone --nproc_per_node 1 -m src.edit_regen.leakage.training.finetune \
        --method long_stories_short --config olmo_long_stories_presidio_ref \
        --reference_idx 0 --output_dir outputs/leakage/models/long_stories_short/olmo_long_stories_presidio_ref_0 \
        [--deepspeed config/leakage/deepspeed_stage2_constant.json] [--num_train_epochs 20 ...]

The recipe (Appx. D.2: lr 1e-5 constant, effective batch 64, bf16, seed 2137,
1 epoch) is in the configs' defaults; any TrainingArguments flag overrides it.
"""

from __future__ import annotations

import os

import torch

from src.edit_regen.runtime import run_training, set_seed

from .callbacks import state_dict_for_saving
from .factory import get_trainer
from .models import CHECKPOINT_FILENAME, load_model_and_tokenizer
from .text_config import parse_args


def save_full_model(model, trainer, training_args) -> None:
    """Write the full state dict to ``<output_dir>/non_lora_trainables.bin``."""
    is_main = trainer.is_world_process_zero()
    engine = trainer.deepspeed
    full_state_dict = None
    if engine is not None and engine.zero_optimization_stage() == 3:
        # ZeRO-3 shards the weights over the ranks: every rank takes part in
        # gathering them, and rank 0 gets the full 16-bit state dict on CPU.
        full_state_dict = trainer.accelerator.get_state_dict(engine)
    elif is_main:
        # DDP and ZeRO-2 keep the full weights on every rank, so rank 0 alone
        # writes the file.
        full_state_dict = model.state_dict()
    if not is_main:
        return
    output_path = os.path.join(training_args.output_dir, CHECKPOINT_FILENAME)
    torch.save(state_dict_for_saving(full_state_dict, training_args.bf16), output_path)
    print(f"  Saved full model weights to {output_path}")


def main(args: list[str] | None = None) -> None:
    model_args, data_args, training_args = parse_args(args)
    set_seed(training_args.seed)
    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}

    model, tokenizer = load_model_and_tokenizer(model_args, training_args)
    model.config.use_cache = False
    if training_args.bf16 and not training_args.deepspeed:
        # DeepSpeed bf16 trains the bf16 module against fp32 master weights in
        # its optimizer. Without DeepSpeed the same is fp32 weights (initialized
        # from the bf16 load, as DeepSpeed's masters are) under bf16 autocast;
        # AdamW steps of lr 1e-5 applied to bf16 weights would mostly round away.
        model = model.float()

    if training_args.process_index == 0:
        print(model.config)
        if data_args.reference_idx is not None:
            print(f"\n{'=' * 70}")
            print(f"  REFERENCE MODEL  reference_idx={data_args.reference_idx}")
            print("=" * 70)

    trainer = get_trainer(model, tokenizer, data_args, training_args)
    try:
        run_training(trainer, training_args)
        save_full_model(model, trainer, training_args)
    finally:
        trainer.accelerator.end_training()


if __name__ == "__main__":
    main()
