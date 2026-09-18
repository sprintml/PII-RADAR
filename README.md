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
# Fine-tune a configured model; train.yaml defaults to the 10M-pool VAE preset.
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  preset=profile_reconstruction/vae

# Train the conditional DDIM over frozen VAE posterior means on CISPA Slurm.
sbatch bash_scripts/cispa_run.bash bash_scripts/train.bash preset=ddim/vae

# Append Hydra overrides directly after the training script.
sbatch bash_scripts/cispa_run.bash bash_scripts/train.bash preset=ddim/vae \
  +trainer.max_steps=1000 experiment_name=vae_profile_ddim_1k

# Run the same entry point on JURECA (the first argument is the repo script).
sbatch bash_scripts/jureca_run.bash bash_scripts/train.bash preset=ddim/vae

# JURECA keeps W&B files under ./wandb for login-node synchronization.

# Generate the held-out profile corpus from a DDIM checkpoint, one shard per
# allocated GPU. Leaving evaluation.num_samples null covers the whole held-out
# split (50k per eval task), and each shard writes its own `.shard-IIofNN`
# Arrow corpus and metrics document.
sbatch --nodes=1 --time=01:00:00 bash_scripts/jureca_run.bash \
  bash_scripts/ddim_generate_multigpu.bash preset=ddim/vae \
  trainer.output_dir=outputs/profile_ddim/<run> \
  evaluation.ddim_samples_path=evaluation_outputs/<run>/generated_profiles.arrow

# Evaluate a ReGen checkpoint's copy/edit decisions on a benchmark task.
python -m src.edit_regen.evaluate preset=regen/text_profile_ctc \
  evaluation.dataset_task=privasis_zero_vanilla_validation

# Train ReGen: one upsampled pass, joint copy/edit gate and PAD-blank CTC
# replacement, the target profile as text before the document, so a replacement
# may be up to 10x its span's token length.
bash bash_scripts/regen/precompute_template_profiles.bash --workers 64
bash bash_scripts/train.bash preset=regen/text_profile_ctc

# The same recipe over all 30 OpenPII languages.
bash bash_scripts/regen/precompute_template_profiles.bash --workers 128 --language all
bash bash_scripts/train.bash preset=regen/text_profile_ctc_multilingual

# Train the autoregressive profile baseline: SmolLM-135M fine-tuned from its
# published weights on the 10.67M-profile pool, one profile per row, each
# profile's key order drawn independently at cache build time. One
# compute-optimal epoch (2.50B tokens against 134.5M parameters).
bash bash_scripts/regen/precompute_profile_lm.bash --workers 64
bash bash_scripts/train.bash preset=profile_lm/smollm_135m

# Sample 100k profiles and keep the corpus, sharded over every allocated GPU.
sbatch bash_scripts/cispa_run.bash bash_scripts/profile_lm_generate_multigpu.bash \
  preset=profile_lm/smollm_135m \
  evaluation.target_ckpt_path=outputs/profile_lm/<run>/model.pth \
  evaluation.profile_lm.num_samples=100000 \
  evaluation.profile_lm.samples_path=evaluation_outputs/<run>/generated_profiles.arrow
python -m src.edit_regen.evaluation.profile_lm merge \
  --shards 'evaluation_outputs/<run>/profile_lm_generation_metrics.shard-*.json'

# Or warm the replacement head up first on profile pairs (a random source
# profile as the document, the target profile as the conditioning), then run
# the full recipe from that checkpoint.
bash bash_scripts/regen/precompute_replacement_warmup.bash --workers 32
bash bash_scripts/train.bash preset=regen/replacement_warmup

# Or train the reconstruction (V)AE itself on those pairs with the CTC
# objective -- [latent | source profile] in, the target's values out, no
# canvas -- and start the full recipe from it.
bash bash_scripts/train.bash preset=profile_reconstruction/ctc_vae   # or ctc_ae
bash bash_scripts/train.bash preset=regen/replacement_warmup \
  model.architecture.pretrained_ckpt_path=outputs/profile_reconstruction/10M_ctc_vae/model.pth \
  experiment_name=regen_warmup_init_ctc_vae

# Its detection/regeneration evaluation phases.
python -m src.edit_regen.evaluate preset=regen/text_profile_ctc \
  evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth
```

Training uses one root config that selects a complete `preset`. Every setting
lives under `model`, `trainer`, or `data`, and each group stays independently
overridable on top of a preset. To find the exact path for a setting:

```bash
python -m src.edit_regen.config.list_params preset=profile_reconstruction/vae
python -m src.edit_regen.config.list_params --groups
```

See [`config/README.md`](config/README.md) for the layout, the knobs most often
tuned, and adding new components, and
[`docs/training_behaviour.md`](docs/training_behaviour.md) for runtime
behaviour.

Reusable code is grouped under `config`, `data`, `evaluation`, `models`,
`runtime`, and `trainer`; the root command modules only orchestrate those APIs.

## Hub release

`src/edit_regen/hub/modeling_regen.py` is the standalone inference code behind two releases,
[`SprintML/ReGen`](https://huggingface.co/SprintML/ReGen) (latent-conditioned: ModernBERT encoder,
VAE posterior, DDIM profile prior) and [`SprintML/ReGen-Text`](https://huggingface.co/SprintML/ReGen-Text)
(the profile as text before the document, sampled from the 10M pool cache). It depends only on
`torch` and `transformers` (`pyarrow` when sampling pool profiles) and is copied into each export
together with the weights, the model card from `src/edit_regen/hub/cards/` and the tokenizer(s).

```bash
# ReGen: re-serialize the released run + DDIM prior into hub/ReGen, fit the layout prior on the
# 10M pool, and verify parity with the training code on a GPU.
python -m src.edit_regen.hub.export --output hub/ReGen --device cuda:0
# ReGen-Text: the variant follows the checkpoint type; the pool cache path is recorded absolutely.
python -m src.edit_regen.hub.export --regen outputs/regen/regen_text_eq_fft/model.pth --device cuda:0

# Then publish code, config, card and tokenizers (the weights stay local: org storage quota).
hf upload SprintML/ReGen hub/ReGen . --exclude 'model.safetensors' --exclude '__pycache__/*'
hf upload SprintML/ReGen-Text hub/ReGen-Text . --exclude 'model.safetensors' --exclude '__pycache__/*'
```

`python -m src.edit_regen.hub.export --help` lists the checkpoint paths. For ReGen the encoder and
posterior are exported from the DDIM's source VAE; when that differs from the VAE the ReGen run was
warm-started from, pass `--allow-vae-mismatch`. `scripts/regen_demo.py --model hub/ReGen-Text
--sample-profile` runs one document through either export.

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
