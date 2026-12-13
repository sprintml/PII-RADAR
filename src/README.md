# Developer guide

How to train, evaluate, export and plot with this repository. The project overview, abstract and
citation are in the [top-level README](../README.md). Every command below runs from the repository
root, and every path in code font is relative to it.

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
torchrun --standalone --nproc_per_node=1 --module src.radar.finetune \
  preset=pii_radar

# The same under Slurm (one torchrun launcher per node, one worker per visible
# GPU), with Hydra overrides after the training script.
sbatch --gres=gpu:4 bash_scripts/slurm_run.bash bash_scripts/train.bash \
  preset=pii_radar \
  +trainer.max_steps=1000 experiment_name=pii_radar_1k

# Train PII-RADAR: one upsampled pass, joint copy/edit gate and PAD-blank CTC
# replacement, the target profile as text before the document, so a replacement
# may be up to 10x its span's token length. The default mixture is the
# 30-language templates plus 100k with an inserted IP address each; the template
# caches draw their profiles from the 10M pool, whose cache is built once.
bash bash_scripts/cache/precompute_10m_profiles.bash --workers 64
bash bash_scripts/cache/precompute_template_profiles.bash --workers 128 --language all
bash bash_scripts/cache/precompute_template_profiles.bash --workers 32 --language all \
  --insert-ip --sample-documents 100000
bash bash_scripts/train.bash preset=pii_radar

# The same recipe with four target profiles in the prefix, one per person.
bash bash_scripts/train.bash preset=multiperson

# Score a PII-RADAR checkpoint's PII detection: the fixed-threshold sweep over the
# transfer benchmarks (one task per allocated GPU under Slurm), and the
# threshold grid on AI4Privacy English validation.
sbatch bash_scripts/slurm_run.bash bash_scripts/eval/radar_detection.bash \
  experiment_name=<run>
python -m src.radar.evaluate preset=pii_radar \
  evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/radar/<run>/model.pth \
  'evaluation.thresholds=[0.25,0.35,0.5,0.65,0.75]'
```

Training uses one root config that selects a complete `preset`. Every setting
lives under `model`, `trainer`, or `data`, and each group stays independently
overridable on top of a preset. To find the exact path for a setting:

```bash
python -m src.radar.config.list_params preset=pii_radar
python -m src.radar.config.list_params --groups
```

See [`config/README.md`](../config/README.md) for the layout, the knobs most often
tuned, and adding new components.

Reusable code is grouped under `config`, `data`, `evaluation`, `models`,
`runtime`, and `trainer`; the root command modules only orchestrate those APIs.

## Detection benchmark

`src/detection_bench` is the benchmark behind the paper's detection tables: it exports the seven public
benchmarks, runs PII-RADAR and the baseline scrubbers over them, scores every system at the span and token
level on ICU word segments, and measures throughput and replacement quality. It is a package of its own with
its own extra (`uv sync --frozen --extra detection-bench`); the only module it reads from outside itself is
`src.radar.hub.releases`, to find the PII-RADAR export it scrubs with. Its commands run as
`python -m src.detection_bench.commands.<name>`, its launchers are under `bash_scripts/detection_bench/`, and
its tests under `tests/detection_bench/` are skipped when the extra is not installed. See the
[benchmark guide](detection_bench/README.md).

`python -m src.radar.evaluate` above is a different, lighter measurement: PII-RADAR alone, scored on model
tokens during development.

## Hub release

`src/radar/hub/modeling_radar.py` is the standalone inference code behind
[`SprintML/PII-RADAR`](https://huggingface.co/SprintML/PII-RADAR): the profile as text before the
document, sampled from the 10M pool cache. It depends only on `torch` and `transformers` (`pyarrow`
when sampling pool profiles) and is copied into the export together with the weights, the model card
from `src/radar/hub/cards/` and the tokenizer.

```bash
# The PII-RADAR builds this repository keeps, one row per revision.
python -m src.radar.hub.releases

# Re-serialize a revision into its own directory (the pool cache path is recorded
# absolutely) and verify parity with the training code on a GPU.
python -m src.radar.hub.export --device cuda:0                          # main -> outputs/hub/PII-RADAR
python -m src.radar.hub.export --revision <name> --device cuda:0        # -> outputs/hub/PII-RADAR-<name>
python -m src.radar.hub.export --radar outputs/radar/<run>/model.pth --output outputs/hub/PII-RADAR-<run>-staging

# The Hub repository holds revision pii_radar, the build the paper reports, with its weights:
# export it into a directory of its own and upload that.
python -m src.radar.hub.export --revision pii_radar --output outputs/hub_release/PII-RADAR --device cpu
hf upload SprintML/PII-RADAR outputs/hub_release/PII-RADAR . --exclude '__pycache__/*'
```

`src/radar/hub/releases.py` is that list: each revision names the training run, the pool cache
it samples from and the model card it ships. Registering a run is how it becomes exportable *and*
benchmarkable -- `bash_scripts/eval/radar_detection.bash revision=<name>` expands the row into
the evaluator's `experiment_name=`, `preset=` and `evaluation.target_ckpt_path=`, so two PII-RADAR
versions are compared by name rather than by retyped paths. A row ships PII-RADAR's model card unless it
names its own, since an export is a build under evaluation until it is published.
`python -m src.radar.hub.export --help` lists the defaults. `python -m src.radar.hub.demo
--sample-profile` runs one document through the export, and `--revision <name>` runs it through any
registered build, which is the quickest way to see two of them on the same document.

## Paper figures

```bash
uv sync --frozen --extra plots
python -m src.radar.visualization                              # every figure the paper includes
python -m src.radar.visualization --visual missed_tpr --watch  # one, rerendered on save
```

The figures read live data symlinks under `outputs/plot_data/` and are listed and tuned
in [`config/visualization/figures.yaml`](../config/visualization/figures.yaml) and
the panel recipes beside it; each is written to `outputs/plots/paper/<name>.png` and
`.pdf` under the file name the paper includes it by. See the
[visualization guide](radar/visualization/README.md) for the recipes
and how the gains are read.
