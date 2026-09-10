# Configuration

Every setting lives under one of three names:

| | holds | override path |
| --- | --- | --- |
| `model` | what is built — architecture, backbone, and each adapter | `model.encoder.hidden_dim=768` |
| `trainer` | how it is optimized — the recipe | `trainer.learning_rate=3e-5` |
| `data` | what it is trained on | `data.num_samples=1000` |

A **preset** bundles one complete choice of all three, plus the adapters that
choice needs. `train.yaml` defaults to `preset: regen`; picking a different
preset is normally the whole command:

```bash
bash bash_scripts/train.bash preset=profile_reconstruction/vae_qformer
```

Every `profile_reconstruction` preset trains on the 10.67M-profile pool
(`data/profile_pairs=ten_m`, 21 fields, both subsets concatenated, 50k held out
from each) for three epochs, saving once per epoch. Build that cache first with
`bash bash_scripts/regen/precompute_10m_profiles.bash --workers 64`. To train on
Privasis-Zero instead, override the data group:

```bash
bash bash_scripts/train.bash \
  preset=profile_reconstruction/vae_qformer \
  data/profile_pairs=full \
  trainer.num_train_epochs=10
```

Individual groups stay overridable on top of a preset, so a one-off variant
never needs a new file:

```bash
bash bash_scripts/train.bash \
  preset=profile_reconstruction/vae_qformer \
  trainer/profile=overfit \
  data/profile_pairs=sampled_canvas \
  model/encoder=modernbert_pretrained \
  trainer.learning_rate=3e-5 \
  experiment_name=lr_probe
```

Give any run with direct overrides its own `experiment_name`, or it writes into
another run's output directory.

## Finding the key you want

`list_params` composes the run and prints every path you can type, with its
type, its resolved value, and whether it needs the `+` prefix (see below):

```bash
python -m src.edit_regen.config.list_params preset=profile_reconstruction/vae_qformer
python -m src.edit_regen.config.list_params preset=regen --filter steps
python -m src.edit_regen.config.list_params --all          # + inherited HF fields
python -m src.edit_regen.config.list_params --groups       # every group and its options
```

To see the fully resolved config without loading data or a model:

```bash
python -m src.edit_regen.finetune --cfg job --resolve preset=regen
```

### The `+` prefix

Hydra accepts a bare `path=value` override only for a key some selected YAML
file writes. For anything else — most of the Hugging Face trainer surface —
prefix it with `+`:

```bash
+trainer.max_steps=500          # not written by any recipe
+trainer.resume_from_checkpoint=true
+data.canvas_max_length=512     # unless the sampled-canvas variant is selected
trainer.learning_rate=3e-5      # written by every recipe, so no +
```

`list_params` marks each key `needs +` exactly when the bare form would fail —
and the reverse also errors, so `+trainer.max_steps=3` is rejected on a preset
whose recipe already sets `max_steps`. `++path=value` works in both cases if you
would rather not check.

### Wrong-level overrides are rejected

Only `experiment_name`, `model`, `trainer`, `data`, `evaluation` and the
`precompute*` blocks are read at the config root. Anything else there used to be
accepted and silently ignored; now it raises and names the path you meant:

```text
$ ... num_train_epochs=5
ValueError: Unknown top-level config key 'num_train_epochs'.
Did you mean 'trainer.num_train_epochs'?
```

## The knobs most often tuned

| setting | path |
| --- | --- |
| learning rate | `trainer.learning_rate` |
| epochs / step cap | `trainer.num_train_epochs`, `trainer.max_steps` |
| effective batch across ranks | `trainer.global_train_batch_size` |
| per-device microbatch | `trainer.per_device_train_batch_size` |
| schedule and warmup | `trainer.lr_scheduler_type`, `trainer.warmup_steps` |
| adapter learning rates | `trainer.encoder_learning_rate`, `trainer.qformer_learning_rate`, `trainer.projector_learning_rate`, `trainer.decoder_lora_learning_rate`, `trainer.posterior_learning_rate` |
| KL warmup fraction and max beta | `trainer.vae_kl_warmup_ratio`, `trainer.vae_kl_beta_max` |
| format margin and auxiliary weight | `trainer.format_margin`, `trainer.format_loss_weight` |
| logging cadence | `trainer.logging_steps`, `trainer.prediction_logging_steps` |
| checkpointing | `trainer.save_strategy`, `trainer.save_steps`, `trainer.save_total_limit` |
| W&B on/off | `trainer.report_to` |
| training rows | `data.num_samples`, `data.eval_num_samples` |
| dataset tasks | `data.tasks`, `data.eval_tasks` |
| sampled canvas width | `data.canvas_max_length`, `data.full_canvas_probability` |
| encoder size | `model.encoder.hidden_dim`, `model.encoder.depth` |
| encoder attention direction | `model.encoder.decoder_is_causal` |
| ModernBERT mean pooling | `model.encoder.pooling` (`mean` or `windowed_mean`) |
| Q-Former query count (k) | `model.qformer.num_query_tokens` |
| decoder LoRA rank | `model.lora.rank` |
| posterior width | `model.vae.intermediate_dim` |
| trainable parts | `model.trainable.components` |
| variable-length replacement objective | `model.architecture.replacement_objective` |
| replacement output slots per span | `model.architecture.replacement_canvas_slots` |
| replacement validation cadence | `trainer.replacement_eval_steps`, `trainer.replacement_eval_samples` |
| stop a collapsed replacement run | `trainer.stop_on_collapse` |
| resume a checkpoint | `model.architecture.pretrained_ckpt_path` |
| import an adapter to start from | `model.architecture.initialization_ckpt_path` |
| frozen VAE for the DDIM | `model.architecture.vae_checkpoint_path` |
| frozen deterministic encoder for the DDIM | `model.architecture.deterministic_checkpoint_path` |

`trainer.global_train_batch_size` is the effective batch across ranks and
accumulation; Python derives `gradient_accumulation_steps` from `WORLD_SIZE` and
rejects non-divisible combinations, so changing cluster size cannot silently
change the intended batch.

`trainer.trainer_class` defaults to `auto`, which picks the trainer from
`model.architecture.llm_name`: `ProfileConditionedReGenTrainer` for
`profile_conditioned_regen_*`, `VAEProfileDDIMTrainer` for `vae_profile_ddim`,
`DeterministicProfileDDIMTrainer` for `deterministic_profile_ddim`,
`ReGenTrainer` for `regen_*`, `ProfileEncodingTrainer` for `profile_encoding_*`,
and the standard Hugging Face `Trainer` otherwise. Set it explicitly to bypass
that inference.

`preset=profile_reconstruction/vae_format_verify` adds exact best-valid versus
best-invalid margin losses to the usual VAE reconstruction and KL objective.
It uses target field annotations and target token-slot shapes for every
identifier field in the reconstruction report (`TEN_M_IDENTIFIER_FIELDS`), with
separate semantic rules for Luhn, dates, expiry months, CVV digits, email
structure, and IP addresses.
The shape constraint preserves the target spelling, separators, case and token
lengths; it does not accept every format in the evaluation inventory. Invalid
or unsupported semantic targets are skipped and counted. Per-field format
losses and rule coverage are reported alongside the existing reconstruction
metrics. Reconstruction CE remains active and decoding stays greedy.

The auxiliary objective sums rule hinges within each profile, then averages
over profiles (including profiles without eligible identifiers). W&B/Trainer
logs expose `vae_format_loss`, `vae_weighted_format_loss`,
`profile_format_loss/<field>`, and
`profile_format_rule_loss/<field>/<rule>`. Field and rule means use their
eligible counts; `profile_format_coverage/<field>/<rule>` and
`profile_format_count/<field>/<rule>/<reason>` distinguish missing values,
invalid targets, unsupported encodings/layouts, incomplete spans, and constraints
whose candidate domain contains no invalid value. All format statistics use
the full training logging window and global distributed sums/counts.

Semantic checks have no current-date, issuer, bank-existence, deliverability,
or address-allocation requirements. Numeric slash birth dates accept either
day-first or month-first interpretation. Corpus email markers are preserved
explicitly, including `[at]`, `(at)`, and `[dot]`. Raw greedy validity and
diversity remain available through the reconstruction evaluator; its checksum
table covers Luhn, the only arithmetic rule the schema still carries.

The format margin defaults to `1.0` and its auxiliary weight to `0.1`. The
default maximum VAE KL beta is `0.001`, including the ordinary VAE preset;
explicit beta overrides still take precedence and `negative_elbo` remains an
unweighted diagnostic. For example:

```bash
bash bash_scripts/train.bash preset=profile_reconstruction/vae_format_verify \
  trainer.format_loss_weight=0.1 trainer.format_margin=1.0
```

`preset=ddim/vae` trains on the same 10.67M-profile pool as the
`profile_reconstruction` presets (`data/profile_pairs=ten_m_ddim`, which is
`ten_m` with the held-out split capped at 512 profiles for the trainer's
representation-space validation and rank-zero decode cohort). Its frozen source
VAE is `10M_vae_smaller_beta_16ep_verified/model.pth`, and `model/ddim=ten_m`
widens the layout-conditioning vector to that corpus's 21 fields. Those three
choices name one schema and only move together: training on Privasis-Zero means
overriding all of `data/profile_pairs=ddim`, `model/ddim=base` and
`model.architecture.vae_checkpoint_path` at once. A mismatch is rejected at
startup rather than silently truncating the layout.

`preset=ddim/deterministic` trains the same posterior-space denoiser
architecture as `preset=ddim/vae`, but against a frozen **deterministic**
`profile_reconstruction/modernbert*`-style checkpoint (no VAE/posterior stage
required) via `model.architecture.deterministic_checkpoint_path`. That
checkpoint is Privasis-trained, so this preset keeps the `model.ddim` base
topology and the `data/profile_pairs/ddim` dataset unchanged. The
wandb text-decode monitor and CLI evaluation (`src.edit_regen.evaluate`) are
not implemented for this variant yet — a rank-zero monitor step raises
`NotImplementedError` if `trainer.report_to` includes `wandb`; run with a
`report_to` that omits it. Representation-space validation metrics (loss,
mean/std drift, sliced Wasserstein distance) still run normally.

## The natural-document replacement recipe

`preset=profile_conditioned_regen_natural` trains the same fixed
profile-conditioned recipe on real DCLM documents with independently sampled
10M profiles (`data/conditioned=natural_500k`). Its replacements have their own
token length, so source and target documents do not align and the aligned
copy/edit CE cannot supervise them. Pick the objective per run:

```bash
bash bash_scripts/train.bash preset=profile_conditioned_regen_natural \
  model.architecture.replacement_objective=ce \
  experiment_name=dclm_normal_500k
```

The gate still sees the original document. A second bidirectional pass keeps
each source span and appends `model.architecture.replacement_canvas_slots`
existing PAD tokens as output slots; only those slots receive replacement loss.
PAD is both the CE stop label and the CTC blank, so neither objective adds a
parameter, an embedding row, or an output head, and the checkpoint ABI is the
same as the aligned recipe's. The slot count is derived from source coordinates
only — it never reveals a target length — and a cache whose widest replacement
needs more slots than are configured is rejected at startup rather than
filtered or truncated.

Because there are no aligned token targets, the Hugging Face evaluation loop
cannot score this recipe. `trainer/conditioned_regen=replacement` instead runs
source-coordinate detection on AI4Privacy English validation every
`trainer.replacement_eval_steps` steps and writes the best eligible checkpoint
to `<output_dir>/best_validation` with a `replacement_objective.json` sidecar
recording the objective and decoder. A threshold whose FPR is at least 0.98 or
whose recall is at most 0.005 is a failed detector and is never eligible, even
when its F1 is high on a PII-dense benchmark. `trainer.stop_on_collapse`
defaults to false, so a transient collapse does not truncate the epoch; each
one is appended to `<output_dir>/quality_warnings.jsonl`. Training logs
`copy_loss`, `edit_loss`, `{ce,ctc}_loss`, `gate_precision`, `gate_recall` and
`gate_fpr`, with no decoded prediction tables.

Evaluate a trained checkpoint with `evaluation.phase`:

```bash
# Detection over a threshold grid, on the validation task only.
python -m src.edit_regen.evaluate preset=profile_conditioned_regen_natural \
  evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/regen/<run>/best_validation/model.pth \
  'evaluation.thresholds=[0.25,0.35,0.5,0.65,0.75]'

# Detection plus end-to-end variable-length regeneration.
python -m src.edit_regen.evaluate preset=profile_conditioned_regen_natural \
  evaluation.phase=paired \
  evaluation.target_ckpt_path=outputs/regen/<run>/best_validation/model.pth \
  evaluation.paired_cache=data/profile_conditioned_500k/dclm_500k_v4

# Fixed-threshold detection across the transfer benchmarks.
python -m src.edit_regen.evaluate preset=profile_conditioned_regen_natural \
  evaluation.phase=detection \
  evaluation.target_ckpt_path=outputs/regen/<run>/best_validation/model.pth
```

`phase=paired` reads the checkpoint's `replacement_objective.json` and refuses
to decode with a different objective or canvas width than the one it was
trained under. A threshold grid is rejected on any task but English
validation; the frozen 10k holdout runs at 0.5, or at a threshold selected on
validation and passed as `evaluation.selection_json`, over all 10,000 records.


## Layout

```text
config/
├── run/                        # Hydra's configuration root
│   ├── train.yaml              # training command
│   ├── evaluate.yaml           # ReGen/DDIM evaluation command and its options
│   ├── evaluate_profile_reconstruction.yaml   # (V)AE reconstruction evaluation
│   ├── _hydra.yaml             # Hydra behaviour + default experiment_name
│   ├── preset/                 # complete run bundles
│   │   ├── regen.yaml  profile_encoding.yaml
│   │   ├── profile_conditioned_regen.yaml
│   │   ├── profile_conditioned_regen_natural.yaml
│   │   ├── ddim/{vae,deterministic}.yaml
│   │   └── profile_reconstruction/{base,modernbert,modernbert_qformer,
│   │       modernbert_sample_canvas,modernbert_qformer_sample_canvas,
│   │       fixed_noise,vae,vae_format_verify,vae_warm_start,
│   │       vae_qformer,vae_qformer_warm_start,
│   │       vae_qformer_sample_canvas}.yaml
│   ├── model/
│   │   ├── architecture/       # Python model + tokenizer implementation
│   │   ├── backbone/           # pinned pretrained checkpoint
│   │   ├── encoder/            # profile encoder
│   │   ├── qformer/            # learned-query pooling
│   │   ├── projector/          # LLM-space projector
│   │   ├── vae/                # Gaussian posterior
│   │   ├── ddim/               # posterior-space diffusion
│   │   ├── lora/               # frozen-decoder LoRA rank
│   │   └── trainable/          # which parts get gradients
│   ├── trainer/
│   │   ├── _common.yaml        # settings every recipe family shares
│   │   ├── regen/{base,low_lr}.yaml
│   │   ├── profile/{base,campaign_modernbert,overfit,vae,vae_format_verify,fixed_noise_10ep}.yaml
│   │   ├── conditioned_regen/{base,replacement}.yaml
│   │   └── ddim/{base,deterministic}.yaml
│   └── data/
│       ├── synthetic/{full,smoke,precompute}.yaml
│       ├── profiles/{full,smoke,precompute}.yaml
│       ├── profile_pairs/{full,ddim,sampled_canvas,ten_m,ten_m_ddim,ten_m_smoke}.yaml
│       └── conditioned/{full,natural_500k,precompute}.yaml
└── tasks/                      # low-level dataset task catalog
    ├── privasis.yaml  privasis_profiles.yaml
    ├── privasis_profile_pairs.yaml  regen_eval.yaml
    ├── ten_m_profiles.yaml
```

The distinction between neighbours: a `model/backbone` config identifies a
pretrained checkpoint, `model/architecture` selects the Python implementation in
`src/edit_regen/models/`, a `data/` config selects training data and sampling
policy, and `tasks/` holds the paths and constructor settings for individually
loadable tasks. Each precompute command lives beside the variants of the dataset
it builds. Evaluation is a root command because it can select across data
groups.

## Adding a variant

A new option contains only its differences from the file it inherits:

```yaml
# @package data
defaults:
  - full
  - _self_

name: privasis_profile_pairs_tiny
num_samples: 512
```

Same pattern for trainer recipes: a new schedule for ReGen belongs under
`run/trainer/regen/`; a recipe for another architecture gets its own family
directory, inheriting `/trainer/_common`. Add an entry to `tasks/` only when a
dataset constructor, path, or split is new.

A new preset lists the groups it selects, `@package _global_`, with additions
before any `override` entries:

```yaml
# @package _global_
defaults:
  - /preset/profile_reconstruction/vae   # absolute, for a nested sibling
  - /model/qformer: base                 # additions first
  - override /model/encoder: modernbert_pretrained_qformer
  - _self_

experiment_name: my_variant
```

## Run names and outputs

The default name is derived from the four selected components:

```text
regen__qwen3_0_6b__privasis__base
```

It controls both the Hugging Face run name and the output directory; a preset
usually sets a literal `experiment_name` instead. Each completed training run
writes `saved_config.json`, `resolved_config.yaml`, and the canonical checkpoint
`model.pth` there.

`evaluate.yaml` derives `evaluation.target_ckpt_path` from
`${trainer.output_dir}`, so evaluating a run means composing it with the same
preset (and the same `experiment_name=` if a script injected one).
`evaluate_profile_reconstruction.yaml` derives
`reconstruction_eval.target_ckpt_path` and `reconstruction_eval.output_dir` the
same way.

## Evaluating a profile-reconstruction run

`python -m src.edit_regen.evaluate` covers ReGen, profile-conditioned ReGen, and
the profile DDIM. The `profile_reconstruction/*` presets use a separate,
two-phase command, because the GPU decode and the CPU analysis are worth running
independently:

```bash
# 1. GPU decode, under Slurm. Hydra overrides pass straight through.
RECON_EVAL_WORLD_SIZE=4 sbatch --array=0-3 \
  slurm/profile_reconstruction_eval.sbatch \
  preset=profile_reconstruction/vae_warm_start \
  experiment_name=profile_reconstruction_vae_modernbert_warm_start_bidirectional_20ep

# 2. CPU metrics. Reads the decode manifest, so it needs no preset.
python -m src.edit_regen.evaluation.profile_reconstruction metrics \
  --run-dir outputs/profile_reconstruction/<experiment_name>/reconstruction_eval
```

Phase one writes Arrow shards of decoded token ids, per-profile cross-entropy,
and raw posterior parameters; phase two turns those into the CSV tables under
`reconstruction_eval/metrics/` and installs a `REPORT_INSTRUCTIONS.md` next to
them describing how to write the report. `reconstruction_eval.num_profiles`
defaults to 10,000 of the 129,362-row validation split; set it to `null` for the
complete split.

The decode phase deliberately fails closed outside a one-GPU Slurm allocation,
and it ignores the preset's `initialization_ckpt_path`/`pretrained_ckpt_path`
because it restores `reconstruction_eval.target_ckpt_path` explicitly.

## Four-window ModernBERT pooling

Select `model.encoder.pooling=windowed_mean` with a ModernBERT mean-pooling
preset to produce four embeddings per profile:

```bash
sbatch bash_scripts/cispa_run.bash bash_scripts/train.bash \
  preset=profile_reconstruction/modernbert \
  model.encoder.pooling=windowed_mean \
  experiment_name=modernbert_windowed_mean
```

The same override works with `preset=profile_reconstruction/vae`. The encoder
kind stays `modernbert`, and no `model/qformer` component is needed. The default
`mean` mode still produces one embedding.

For `L` valid tokens, let `W = ceil(L/2)`. The four slots contain the means of
the whole sequence, the first `W` tokens, the last `W` tokens, and `W` tokens
starting at zero-based index `floor((L-W)/2)`, in that order. For `ABCDEFGH`,
these are all tokens, `ABCD`, `EFGH`, and `CDEF`; for `ABCDE`, they are all
tokens, `ABC`, `CDE`, and `BCD`. If exact centering is impossible, the middle
window starts at the earlier position.

Window positions count only tokens with a valid attention mask, including
special tokens. Padding and masked gaps do not count. Short profiles still
produce four slots, with duplicate windows when needed; profiles with no valid
tokens are rejected. Pooling adds no learned parameters and preserves encoder
gradients. Reconstruction and conditioning use the existing multi-slot paths.

Reconstruction checkpoints record the pooling mode and slot count. DDIM source
loading restores the checkpoint's pooling mode; use `model.ddim.latent_slots=4`
for a `windowed_mean` source checkpoint. Older ModernBERT checkpoints without
pooling metadata use `mean`.

## Couplings the config cannot enforce

These are checked in Python, after the model starts loading, and are the ones
worth knowing before launching a long job:

- `model.encoder.kind == "modernbert_qformer"` requires `model/qformer` to be
  selected, and vice versa (`src/edit_regen/models/factory.py`).
- `VAEProfileEncodingTrainer` and `VAEFormatVerifyTrainer` require `model/vae`
  to be selected, and `model/vae` requires one of those trainers.
- `model.ddim.latent_slots` must equal the source checkpoint's encoder slot
  count: one for `mean`, four for `windowed_mean`, or the Q-Former
  `num_query_tokens`. This applies to both VAE and deterministic DDIM sources.
- `model.ddim.layout_fields` must equal the field count of the corpus selected
  by `data/profile_pairs` (Privasis 20, 10M pool 21); the DDIM trainer rejects
  a mismatch at construction (`src/edit_regen/trainer/vae_profile_ddim.py`).
- `model.encoder.freeze_embedding=false` is rejected outright, so no Qwen
  parameter can enter the optimizer.

## Other commands

Precomputation and evaluation take the same selections:

```bash
bash bash_scripts/regen/precompute.bash \
  data/synthetic=full \
  precompute.workers=8

bash bash_scripts/regen/precompute_privasis_profiles.bash \
  precompute_profiles.workers=32

# The 10.67M profile pool that profile_reconstruction trains on by default.
bash bash_scripts/regen/precompute_10m_profiles.bash --workers 64

python -m src.edit_regen.evaluate \
  trainer/regen=low_lr \
  evaluation.dataset_task=privasis_zero_vanilla_validation

python -m src.edit_regen.evaluate \
  preset=profile_conditioned_regen \
  evaluation.dataset_task=ai4privacy_pii_masking_300k_english_validation

sbatch slurm/spy_eval.sbatch \
  preset=profile_conditioned_regen \
  trainer.output_dir=models/profile_conditioned_regen_fixed_noise_init
```

Each ReGen evaluation writes both the machine-readable
`<task>_*_metrics.json` under `evaluation.output_dir` and an artifact directory
under `evaluation.artifact_dir` (default `${evaluation.output_dir}/artifacts`)
holding per-record Arrow counters, a provenance manifest, the report's CSV
tables and `REPORT_INSTRUCTIONS.md`. Reports are written from the artifacts.
Set `evaluation.artifact_dir=null` to skip them, or
`evaluation.artifact_checkpoint_sha256=false` to skip hashing a multi-gigabyte
checkpoint on a smoke run. The CSV phase needs no GPU and can be re-run:

```bash
python -m src.edit_regen.evaluation.regen metrics \
  --run-dir evaluation_outputs/artifacts/<run>/<task>

python -m src.edit_regen.evaluation.regen report \
  --root evaluation_outputs/artifacts
```

For what the models, datasets, and evaluators actually do at runtime — cache
schemas, metric names, reporting cadences, AI4Privacy task semantics — see
[`docs/training_behaviour.md`](../docs/training_behaviour.md).
