# Configuration

Hydra composes a run from four independent choices:

```text
architecture + backbone + dataset source/variant + training recipe = run
```

There is no one-file-per-experiment layer. New variants extend a nearby base,
so adding more datasets and recipes does not require duplicating every possible
combination.

## Layout

```text
config/
├── run/                              # Hydra's configuration root
│   ├── train.yaml                    # training command
│   ├── precompute.yaml               # cache command and its options
│   ├── evaluate.yaml                 # evaluation command and its options
│   ├── base.yaml                     # default component selections
│   ├── architecture/                 # Python implementation choices
│   ├── backbone/                     # pretrained checkpoints
│   ├── profile_encoder/              # opt-in profile encoder settings
│   ├── profile_projector/            # opt-in LLM-space projector settings
│   ├── dataset/
│   │   └── privasis_synthetic/
│   │       ├── full.yaml
│   │       └── smoke.yaml
│   └── recipe/
│       └── regen/
│           ├── base.yaml
│           └── low_lr.yaml
└── tasks/                            # low-level dataset task catalog
    ├── privasis.yaml
    └── regen_eval.yaml
```

The names are intentionally distinct. A `backbone` config identifies a
pretrained model, while `src/edit_regen/models/` contains Python code. A
`dataset` config selects training data and sampling policy, while `tasks/`
contains the paths and constructor settings for individually loadable tasks.
Command-specific precompute and evaluation options live directly in their
command YAML files, so there are no same-named file/directory pairs.

## Selecting variants

The normal Privasis synthetic dataset is the default. Select its bounded smoke
variant with the nested Hydra group:

```bash
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  dataset/privasis_synthetic=smoke
```

Selections compose independently:

```bash
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  architecture=regen_qwen3 \
  backbone=qwen3_0_6b \
  dataset/privasis_synthetic=full \
  recipe/regen=low_lr
```

The defaults may all be omitted. For one-off probes, override resolved values
instead of creating another YAML:

```bash
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  recipe.learning_rate=3e-5 \
  dataset.num_samples=10000 \
  experiment_name=lr_probe_10k
```

Give direct recipe or dataset overrides a unique `experiment_name` so the run
cannot accidentally reuse another output directory.

`recipe.trainer_class` defaults to `auto`, which selects `ReGenTrainer` for a
`regen_` architecture, `ProfileEncodingTrainer` for a `profile_encoding_`
architecture, and the standard Hugging Face `Trainer` otherwise. Set it
explicitly to `Trainer`, `ReGenTrainer`, or `ProfileEncodingTrainer` to bypass
that inference. Profile encoding continues to use the standard text collator.

## Adding datasets and recipes

Give every data source its own directory under `run/dataset/`, with a complete
`full.yaml` and small variants that inherit it. For example:

```text
run/dataset/
├── privasis_synthetic/{full,smoke}.yaml
└── another_source/{full,smoke,filtered}.yaml
```

A variant contains only its differences:

```yaml
# @package dataset

defaults:
  - full
  - _self_

name: privasis_smoke
num_samples: 512
```

Use the same pattern for recipe families. A new optimizer schedule for ReGen
belongs under `run/recipe/regen/`; a recipe for another architecture gets its
own family directory. Add an entry to `tasks/` only when a dataset constructor,
path, split, or other loading detail is new.

## Run names and outputs

The default name is derived from the four selected components:

```text
regen__qwen3_0_6b__privasis__base
```

It controls both the Hugging Face run name and `models/<name>`. Each completed
training run writes `saved_config.json`, `resolved_config.yaml`, and the
canonical checkpoint `model.pth` there.

## Other commands

Precomputation and evaluation use the same component selections:

```bash
python -m src.edit_regen.data.precompute_synthetic_pii \
  dataset/privasis_synthetic=full \
  precompute.workers=8

python -m src.edit_regen.data.precompute_privasis_profiles \
  precompute_profiles.workers=32

python -m src.edit_regen.evaluate \
  recipe/regen=low_lr \
  evaluation.dataset_task=privasis_zero_vanilla_validation
```

Inspect the fully resolved training config without loading data or a model:

```bash
python -m src.edit_regen.finetune --cfg job --resolve \
  dataset/privasis_synthetic=smoke recipe/regen=low_lr
```

## Attention backend

The ReGen Qwen architecture selects `attn_implementation: sdpa`. PyTorch's
scaled dot-product attention dispatcher automatically chooses a compatible
fused CUDA implementation where the device, dtype, shape, and attention mask
permit it. The implementation falls back safely when a fused kernel cannot
represent a particular mask.

## Profile encoding configuration

The bidirectional profile encoder and LLM-space projector are opt-in Hydra
groups and do not change the current ReGen defaults or experiment-name shape.
Select the full frozen-decoder training stack explicitly with:

```bash
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  architecture=profile_encoding_qwen3 \
  +dataset/privasis_profiles=full \
  +profile_encoder=base \
  +profile_projector=base
```

`ProfileEncoder` returns one encoder-hidden-width vector. `ProfileProjector`
maps it through a two-layer SiLU MLP and RMSNorm into the LLM token-embedding
space. The combined model places that vector before one shared trainable canvas
vector per target token and reconstructs the profile with one frozen,
bidirectional Qwen pass. Profile checkpoints contain only the trainable adapter
state plus backbone/tokenizer identity; the frozen backbone is reloaded from
`backbone.model_name_or_path`.

`global_train_batch_size` is the effective batch across ranks and accumulation.
Python derives `gradient_accumulation_steps` from `WORLD_SIZE` and rejects
non-divisible combinations, so changing cluster size cannot silently change the
intended batch.

## Training reporting and memory

The base ReGen recipe reduces and reports scalar metrics every 25 optimizer
steps. Decoded prediction and edit tables use the independent
`prediction_logging_steps` cadence (500 by default), because rendering them
requires device-to-host transfers and tokenizer work. Set it to `null` to
disable prediction tables while retaining scalar reporting.

Gradient checkpointing defaults off for the 0.6B backbone. It remains available
for larger models through a recipe or a one-off override:

```bash
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  recipe.gradient_checkpointing=true
```

`ProfileEncodingTrainer` reports teacher-forced `profile_token_accuracy` and
`profile_exact_match` scalars from the frozen LLM's logits at the normal
`logging_steps` cadence. It never decodes profiles or creates prediction tables,
so profile values are not sent to reporting integrations.
