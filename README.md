# Standalone Edit ReGen

## Environment

```bash
uv sync --frozen
source .venv/bin/activate
```

Python 3.12, PyTorch 2.13.0 from the CUDA 12.6 wheel index, and Transformers
5.15.1 are locked in `uv.lock`.

## Commands

The package has two main entry points:

```bash
# Fine-tune a configured model.
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  recipe/regen=low_lr

# Use the same training entry point for the full profile-encoding stack.
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  stack=profile_encoding

# Train the conditional DDIM over frozen VAE posterior means on CISPA Slurm.
sbatch bash_scripts/cispa_run.bash bash_scripts/profile_ddim/train.bash

# Append Hydra overrides directly after the training script.
sbatch bash_scripts/cispa_run.bash bash_scripts/profile_ddim/train.bash \
  recipe.max_steps=1000 experiment_name=vae_profile_ddim_1k

# Run the same entry point on JURECA (the first argument is the repo script).
sbatch bash_scripts/jureca_run.bash bash_scripts/profile_ddim/train.bash

# Evaluate a checkpoint's copy/edit decisions.
python -m src.edit_regen.evaluate \
  evaluation.dataset_task=privasis_zero_vanilla_validation
```

Training uses one root config and selects a complete `stack`; architecture,
backbone, dataset, and recipe groups remain independently overridable. See
[`config/README.md`](config/README.md) for the layout, overrides, cache
preprocessing, and adding new components.

Reusable code is grouped under `config`, `data`, `evaluation`, `models`,
`runtime`, and `trainer`; the root command modules only orchestrate those APIs.
