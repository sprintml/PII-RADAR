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
  trainer/regen=low_lr

# Use the same training entry point for the full profile-encoding stack.
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  preset=profile_encoding

# Train the conditional DDIM over frozen VAE posterior means on CISPA Slurm.
sbatch bash_scripts/cispa_run.bash bash_scripts/train.bash preset=ddim/vae

# Append Hydra overrides directly after the training script.
sbatch bash_scripts/cispa_run.bash bash_scripts/train.bash preset=ddim/vae \
  +trainer.max_steps=1000 experiment_name=vae_profile_ddim_1k

# Run the same entry point on JURECA (the first argument is the repo script).
sbatch bash_scripts/jureca_run.bash bash_scripts/train.bash preset=ddim/vae

# JURECA keeps W&B files under ./wandb for login-node synchronization.

# Evaluate a checkpoint's copy/edit decisions.
python -m src.edit_regen.evaluate \
  evaluation.dataset_task=privasis_zero_vanilla_validation

# Train the two-pass span objective on natural documents, where a replacement
# may have any token length.
bash bash_scripts/train.bash preset=profile_conditioned_regen_natural \
  model.architecture.replacement_objective=ctc

# Its detection/regeneration evaluation phases.
python -m src.edit_regen.evaluate preset=profile_conditioned_regen_natural \
  evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/regen/<run>/best_validation/model.pth
```

Training uses one root config that selects a complete `preset`. Every setting
lives under `model`, `trainer`, or `data`, and each group stays independently
overridable on top of a preset. To find the exact path for a setting:

```bash
python -m src.edit_regen.config.list_params preset=profile_encoding
python -m src.edit_regen.config.list_params --groups
```

See [`config/README.md`](config/README.md) for the layout, the knobs most often
tuned, and adding new components, and
[`docs/training_behaviour.md`](docs/training_behaviour.md) for runtime
behaviour.

Reusable code is grouped under `config`, `data`, `evaluation`, `models`,
`runtime`, and `trainer`; the root command modules only orchestrate those APIs.

## Paper figures and tables

```bash
uv sync --frozen --extra plots
python -m src.edit_regen.visualization collect
python -m src.edit_regen.visualization report --audit-report

# Fast, single-visual paper loop (edit the recipe while this runs).
python -m src.edit_regen.visualization paper --visual global_format --watch
```

The catalog in [`config/visualization/paper.yaml`](config/visualization/paper.yaml)
collects completed evaluation CSVs/JSONs into the separate `plot_data/` directory.
Rendering reads only that snapshot and writes report figures, LaTeX tables,
captions, and review books under `plots_out/{vae,dm,regen}`. Start with
`plots_out/README.md`; see the [visualization guide](src/edit_regen/visualization/README.md)
for refreshing data, optional LaTeX compilation and interpretation boundaries.
The independent paper mode writes compact, tunable visuals to `plots_out/paper/vae`;
its shared knobs and per-visual overrides live in
[`config/visualization/vae_paper.yaml`](config/visualization/vae_paper.yaml).
Use `--kind table` for TeX and an immediate PNG table preview, or `--formats pdf svg png`
for final exports. The legacy `render` command still runs the full report.

The MIA plots ported from `multimodal_memorization/notebooks/scrub.ipynb` and
`new_mias.ipynb` use
live data symlinks under [`plot_data/mia`](plot_data/README.md):

```bash
python -m src.edit_regen.visualization paper --visual mia_redaction --watch
python -m src.edit_regen.visualization paper --visual mia_scrubbers
python -m src.edit_regen.visualization paper --visual mia_loss_attack
python -m src.edit_regen.visualization paper --visual mia_detection_relation
python -m src.edit_regen.visualization paper --visual mia_rmia_comparison
python -m src.edit_regen.visualization paper --visual mia_membership_losses
python -m src.edit_regen.visualization paper --visual mia_loss_differences
```

Select prepared RMIA CSVs or reference-loss pickles and tune these plots in
[`config/visualization/mia_paper.yaml`](config/visualization/mia_paper.yaml).
Exports go to `plots_out/paper/mia`; new files in the linked source directories
are available immediately, without a collection step.
