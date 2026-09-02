# Configuration

Hydra composes a run from four independent choices:

```text
architecture + backbone + dataset source/variant + training recipe = run
```

`train.yaml` is the single training root. Its `stack` choice bundles coordinated
architecture, dataset, and recipe groups; individual groups can still be
overridden for one-off variants.

## Layout

```text
config/
├── run/                              # Hydra's configuration root
│   ├── train.yaml                    # training command
│   ├── evaluate.yaml                 # evaluation command and its options
│   ├── base.yaml                     # default component selections
│   ├── stack/                         # complete training-stack selections
│   │   ├── regen.yaml
│   │   ├── profile_encoding.yaml
│   │   └── profile_encoding_overfit.yaml
│   ├── architecture/                 # Python implementation choices
│   ├── backbone/                     # pretrained checkpoints
│   ├── profile_encoder/              # opt-in profile encoder settings
│   ├── profile_projector/            # opt-in LLM-space projector settings
│   ├── profile_vae/                  # opt-in Gaussian posterior settings
│   ├── profile_ddim/                 # posterior-space diffusion settings
│   ├── dataset/
│   │   ├── privasis_synthetic/{full,smoke,precompute}.yaml
│   │   └── privasis_profiles/{full,smoke,validation,precompute}.yaml
│   └── recipe/
│       ├── regen/{base,low_lr}.yaml
│       ├── profile_encoding/{base,overfit}.yaml
│       └── profile_ddim/base.yaml
└── tasks/                            # low-level dataset task catalog
    ├── privasis.yaml
    └── regen_eval.yaml
```

The names are intentionally distinct. A `backbone` config identifies a
pretrained model, while `src/edit_regen/models/` contains Python code. A
`dataset` config selects training data and sampling policy, while `tasks/`
contains the paths and constructor settings for individually loadable tasks.
Each precompute command lives beside the variants for the dataset it builds.
Evaluation remains a root command because it can select across dataset groups.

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
bash bash_scripts/regen/precompute.bash \
  dataset/privasis_synthetic=full \
  precompute.workers=8

bash bash_scripts/regen/precompute_privasis_profiles.bash \
  precompute_profiles.workers=32

python -m src.edit_regen.evaluate \
  recipe/regen=low_lr \
  evaluation.dataset_task=privasis_zero_vanilla_validation

python -m src.edit_regen.evaluate \
  stack=profile_conditioned_regen \
  evaluation.dataset_task=ai4privacy_pii_masking_300k_english_validation
```

Synthetic ReGen preprocessing emits multiple rows per story. It selects a
seeded anchor profile, renders every exactly aligned compatible profile, then
forms seeded disjoint source-target pairs and drops an unmatched odd profile.
The manifest records both `story_count` and the expanded `record_count`.
Rebuild the synthetic cache before rebuilding its profile-conditioned
derivative so both datasets contain the same expanded rows.

ReGen evaluation keeps the aggregate copy/edit confusion matrix and also writes
`metrics.pii_type_metrics`, keyed by the dataset's original PII annotation
names. Each type reports edit-token TP, FN, TPR, and FNR; profile-conditioned
runs additionally report replacement-token accuracy per type. Copy-token rates
remain aggregate because non-PII tokens do not have a PII type.

Synthetic and profile-conditioned caches include these token annotations.
Caches created with the earlier schemas must be regenerated with the same
precompute commands before cached profile-conditioned evaluation.

The AI4Privacy evaluation tasks use the pinned Hugging Face validation files.
`ai4privacy_pii_masking_300k_english_validation` evaluates the English file;
`ai4privacy_pii_masking_300k_validation` evaluates all six languages. They
derive token-aligned PII positions from each row's exact `privacy_mask`
character offsets, preserve the dataset's label names in per-type metrics, and
skip empty or inconsistent masks. For a profile-conditioned model, the mask
label/value pairs are serialized as encoder input. Because the dataset does not
provide token-aligned alternative profiles, replacement accuracy on these tasks
is same-value reconstruction; TPR/TNR are the intended metrics.

`ai4privacy_pii_masking_300k_english_10k` evaluates the first 10,000 usable
English records from the pinned training file. It uses the training file because
the English validation file contains fewer than 10,000 records.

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

The bidirectional profile encoder and LLM-space projector are selected together
by the profile stack, along with the full profile dataset and its
architecture-specific base recipe:

```bash
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  stack=profile_encoding
```

The overfit canary inherits that preset and overrides only the dataset and
profile-encoding recipe variants:

```bash
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  stack=profile_encoding_overfit
```

`ProfileEncoder` returns one encoder-hidden-width vector. `ProfileProjector`
maps it through a two-layer SiLU MLP and RMSNorm into the LLM token-embedding
space. The combined model places that vector before one shared trainable canvas
vector per target token and reconstructs the profile with one frozen,
Qwen pass. Profiles use ordinary text such as
`age: 42; email: ada@example.com; first_name: Ada`; field names are not special
tokens and every output logit uses the frozen pretrained unembedding. Profile
checkpoints contain only the trainable adapter state plus backbone, tokenizer,
and serialization identity; the frozen backbone is reloaded from
`backbone.model_name_or_path`. Marker-based profile caches and checkpoints are
incompatible with this serialization. Rebuild an existing cache atomically with:

```bash
bash bash_scripts/regen/precompute_privasis_profiles.bash \
  precompute_profiles.force=true
```

Set `profile_encoder.decoder_is_causal=false` to use bidirectional attention in
the frozen Qwen profile decoder. The ModernBERT reconstruction stacks select
this explicitly.

The variational reconstruction stack adds two 768→1024→768 posterior MLPs and
trains with a token-summed negative ELBO. Training samples
`z = mean + std * epsilon`; validation decodes `z = mean`. Its KL coefficient
ramps from zero to one over the first 10% of optimizer updates:

```bash
torchrun --standalone --nproc_per_node=1 --module src.edit_regen.finetune \
  stack=profile_reconstruction_vae_modernbert
```

`stack=profile_reconstruction_vae_modernbert_warm_start` instead imports the
topology-matching bidirectional rank-8 reconstruction adapter configured by
`architecture.initialization_ckpt_path`. A VAE checkpoint is restored with
`architecture.pretrained_ckpt_path`; the two settings have distinct contracts.

Each training log window reports `vae_objective`, reconstruction NLL per
profile and supervised token, raw and beta-weighted KL, negative ELBO, beta,
posterior standard-deviation range, posterior-mean norm, and KL range. The
reconstruction NLL is also split by target token into
`vae_reconstruction_nll{,_per_token}/{profile_tokens,eos_tokens,pad_tokens}`,
with `vae_target_token_fraction/*` giving each bucket's share of the supervised
targets. Qwen closes a profile with `<|im_end|>` and pads with `<|endoftext|>`,
so the two suffixes are reported separately; a tokenizer that maps PAD onto EOS
collapses them into one `eos_pad_tokens` bucket. It also
reports active-dimension counts and fractions using both
`Var_x(mean_j) > 0.01` and mean coordinate KL above `0.01` nat. These numeric
diagnostics are reduced across ranks and are training-only; validation keeps
the deterministic `z = mean` route and standard `eval_*` reporting.

The profile recipe loads frozen Qwen in BF16 while keeping the encoder,
projector, shared canvas, their gradients, and optimizer state in FP32. Adapter
operations explicitly leave autocast, then the projected proto-token and canvas
are cast to Qwen's dtype at the frozen decoder boundary. Setting
`profile_encoder.freeze_embedding=false` is rejected so no Qwen parameter can
enter the optimizer.

`global_train_batch_size` is the effective batch across ranks and accumulation.
Python derives `gradient_accumulation_steps` from `WORLD_SIZE` and rejects
non-divisible combinations, so changing cluster size cannot silently change the
intended batch.

## Profile-conditioned ReGen

The profile-conditioned stack is an extension of ReGen; selecting it does not
change the existing `regen_qwen3` architecture or datasets:

```bash
bash bash_scripts/regen/precompute_profile_conditioned.bash
bash bash_scripts/regen/train.bash stack=profile_conditioned_regen
```

It imports the trained ModernBERT encoder, projector, and bidirectional rank-8
Qwen LoRAs from `architecture.initialization_ckpt_path`. Each training row keeps
the original story and copy/edit labels while adding ModernBERT tokens for the
alternative target profile. The projected profile is prepended as one Qwen
embedding and is removed from the output sequence before the ordinary ReGen
heads and losses run.

`trainable_components.components` selects any of `encoder`, `projector`,
`loras`, `full_decoder`, and `copy_gate`; the default is `[loras, copy_gate]`.
`loras` and `full_decoder` are mutually exclusive. Full-decoder runs merge the
imported LoRA updates into Qwen's dense projections before optimizing the whole
LM. For example:

```bash
bash bash_scripts/regen/train.bash \
  stack=profile_conditioned_regen \
  trainable_components=full_decoder_copy_gate
```

The conditioned evaluator uses fresh aligned alternative-profile pairs and
reports the normal copy/edit rates together with replacement-token accuracy,
reconstructed-story token accuracy, story exact match, and per-PII-type gate
and replacement accuracy.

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

`ProfileEncodingTrainer` reports overall, key-token, value-token, and exact-match
scalars at the normal `logging_steps` cadence, plus the reconstruction NLL split
by target token into
`profile_reconstruction_nll{,_per_token}/{profile_tokens,eos_tokens,pad_tokens}`
with `profile_target_token_fraction/*` shares. Unlike the VAE scalars, these are
sampled on the logging step rather than accumulated over the whole window. With
W&B enabled, it also reports per-field value-token accuracy, such as
`train/profile_value_token_accuracy/age`. It never decodes profiles or sends raw
profile values to reporting integrations. Key, value, and field membership comes
from structural annotations stored alongside the cached token IDs.
