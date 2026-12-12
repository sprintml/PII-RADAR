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
# Fine-tune a configured model; train.yaml has no default preset.
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  preset=regen/text_profile_ctc

# The same on CISPA Slurm, with Hydra overrides after the training script.
sbatch bash_scripts/cispa_run.bash bash_scripts/train.bash preset=regen/text_profile_ctc \
  +trainer.max_steps=1000 experiment_name=regen_text_profile_ctc_1k

# Run the same entry point on JURECA (the first argument is the repo script).
sbatch bash_scripts/jureca_run.bash bash_scripts/train.bash preset=regen/text_profile_ctc

# JURECA keeps W&B files under ./wandb for login-node synchronization.

# Train ReGen: one upsampled pass, joint copy/edit gate and PAD-blank CTC
# replacement, the target profile as text before the document, so a replacement
# may be up to 10x its span's token length. The template cache draws its
# profiles from the 10M pool, whose cache is built once.
bash bash_scripts/regen/precompute_10m_profiles.bash --workers 64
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

# Score a ReGen checkpoint's PII detection: the fixed-threshold sweep over the
# transfer benchmarks (one task per allocated GPU under Slurm), and the
# threshold grid on AI4Privacy English validation.
sbatch bash_scripts/cispa_run.bash bash_scripts/regen_detection_multigpu.bash \
  experiment_name=<run>
python -m src.edit_regen.evaluate preset=regen/text_profile_ctc \
  evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth \
  'evaluation.thresholds=[0.25,0.35,0.5,0.65,0.75]'
```

Training uses one root config that selects a complete `preset`. Every setting
lives under `model`, `trainer`, or `data`, and each group stays independently
overridable on top of a preset. To find the exact path for a setting:

```bash
python -m src.edit_regen.config.list_params preset=regen/text_profile_ctc
python -m src.edit_regen.config.list_params --groups
```

See [`config/README.md`](config/README.md) for the layout, the knobs most often
tuned, and adding new components, and
[`docs/training_behaviour.md`](docs/training_behaviour.md) for runtime
behaviour.

Reusable code is grouped under `config`, `data`, `evaluation`, `models`,
`runtime`, and `trainer`; the root command modules only orchestrate those APIs.

Saved masking, replacement and extraction outputs are scored on CPU, without
models, by `python -m src.edit_regen.iclr_eval.cli` (`uv sync --extra iclr-eval`);
see [`docs/iclr_eval.md`](docs/iclr_eval.md).

## Hub release

`src/edit_regen/hub/modeling_regen.py` is the standalone inference code behind
[`SprintML/ReGen`](https://huggingface.co/SprintML/ReGen): the profile as text before the
document, sampled from the 10M pool cache. It depends only on `torch` and `transformers` (`pyarrow`
when sampling pool profiles) and is copied into the export together with the weights, the model card
from `src/edit_regen/hub/cards/` and the tokenizer.

```bash
# The ReGen builds this repository keeps, one row per revision.
python -m src.edit_regen.hub.releases

# Re-serialize a revision into its own directory (the pool cache path is recorded
# absolutely) and verify parity with the training code on a GPU.
python -m src.edit_regen.hub.export --device cuda:0                          # main -> hub/ReGen
python -m src.edit_regen.hub.export --revision <name> --device cuda:0        # -> hub/ReGen-<name>
python -m src.edit_regen.hub.export --regen outputs/regen/<run>/model.pth --output hub/ReGen-<run>-staging

# Then publish code, config, card and tokenizer (the weights stay local: org storage quota).
hf upload SprintML/ReGen hub/ReGen . --exclude 'model.safetensors' --exclude '__pycache__/*'
```

`src/edit_regen/hub/releases.py` is that list: each revision names the training run, the pool cache
it samples from and the model card it ships. Registering a run is how it becomes exportable *and*
benchmarkable -- `bash_scripts/regen_detection_multigpu.bash revision=<name>` expands the row into
the evaluator's `experiment_name=`, `preset=` and `evaluation.target_ckpt_path=`, so two ReGen
versions are compared by name rather than by retyped paths. A row ships ReGen's model card unless it
names its own, since an export is a build under evaluation until it is published.
`python -m src.edit_regen.hub.export --help` lists the defaults. `scripts/regen_demo.py
--sample-profile` runs one document through the export, and `--revision <name>` runs it through any
registered build, which is the quickest way to see two of them on the same document.

## Paper figures

```bash
uv sync --frozen --extra plots
python -m src.edit_regen.visualization                              # every figure the paper includes
python -m src.edit_regen.visualization --visual missed_tpr --watch  # one, rerendered on save
```

The figures read live data symlinks under `plot_data/` and are listed and tuned
in [`config/visualization/figures.yaml`](config/visualization/figures.yaml) and
the panel recipes beside it; each is written to `plots_out/paper/<name>.png` and
`.pdf` under the file name the paper includes it by. See the
[visualization guide](src/edit_regen/visualization/README.md) for the recipes
and how the gains are read.
