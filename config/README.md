# Configuration

Every setting lives under one of three names:

| | holds | override path |
| --- | --- | --- |
| `model` | what is built — architecture, backbone, and each adapter | `model.encoder.hidden_dim=768` |
| `trainer` | how it is optimized — the recipe | `trainer.learning_rate=3e-5` |
| `data` | what it is trained on | `data.num_samples=1000` |

A **preset** bundles one complete choice of all three, plus the adapters that
choice needs. `train.yaml` defaults to `preset: profile_reconstruction/vae`;
picking a different
preset is normally the whole command:

```bash
bash bash_scripts/train.bash preset=profile_reconstruction/autoencoder
```

Every `profile_reconstruction` and `ddim` preset trains on the 10.67M-profile
pool (`data/profile_pairs=ten_m`, 21 fields, both subsets concatenated, 50k held
out from each), saving once per epoch. Build that cache first with
`bash bash_scripts/regen/precompute_10m_profiles.bash --workers 64`; the
`ten_m_smoke` variant bounds it for wiring checks, `ten_m_sampled_canvas`
collates onto one 448-token canvas, and `ten_m_ddim` caps the held-out split the
way the DDIM trainer validates.

Individual groups stay overridable on top of a preset, so a one-off variant
never needs a new file:

```bash
bash bash_scripts/train.bash \
  preset=profile_reconstruction/vae \
  data/profile_pairs=ten_m_sampled_canvas \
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
python -m src.edit_regen.config.list_params preset=profile_reconstruction/vae
python -m src.edit_regen.config.list_params preset=regen/base --filter steps
python -m src.edit_regen.config.list_params --all          # + inherited HF fields
python -m src.edit_regen.config.list_params --groups       # every group and its options
```

To see the fully resolved config without loading data or a model:

```bash
python -m src.edit_regen.finetune --cfg job --resolve preset=regen/base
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
| adapter learning rates | `trainer.encoder_learning_rate`, `trainer.projector_learning_rate`, `trainer.decoder_lora_learning_rate`, `trainer.posterior_learning_rate` |
| KL warmup fraction and max beta | `trainer.vae_kl_warmup_ratio`, `trainer.vae_kl_beta_max` |
| logging cadence | `trainer.logging_steps`, `trainer.prediction_logging_steps` |
| checkpointing | `trainer.save_strategy`, `trainer.save_steps`, `trainer.save_total_limit` |
| W&B on/off | `trainer.report_to` |
| training rows | `data.num_samples`, `data.eval_num_samples` |
| dataset tasks | `data.tasks`, `data.eval_tasks` |
| sampled canvas width | `data.canvas_max_length`, `data.full_canvas_probability` |
| encoder size | `model.encoder.hidden_dim`, `model.encoder.depth` |
| encoder attention direction | `model.encoder.decoder_is_causal` |
| ModernBERT mean pooling | `model.encoder.pooling` (`mean` or `windowed_mean`) |
| decoder LoRA rank | `model.lora.rank` |
| posterior width | `model.vae.intermediate_dim` |
| trainable parts | `model.trainable.components` |
| CTC frames per source token (replacement capacity) | `model.architecture.upsample_factor` |
| replacement validation kind and cadence | `trainer.replacement_validation` (`detection` / `warmup`), `trainer.replacement_eval_steps`, `trainer.replacement_eval_samples` |
| format inventories the warmup validation scores against | `trainer.replacement_format_inventories` |
| what the CTC term is averaged over | `trainer.replacement_loss_reduction` (`target_tokens` / `profiles`) |
| profile-LM sampling validation | `trainer.generation_eval_steps`, `trainer.generation_eval_samples`, `trainer.generation_reference_samples` |
| profile-LM sampling knobs | `trainer.generation_temperature`, `trainer.generation_top_p`, `trainer.generation_top_k`, `trainer.generation_max_new_tokens` |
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
`ProfileEncodingTrainer` for `profile_encoding_*`, `ProfileLMTrainer` for
`profile_lm_*`, and the standard Hugging Face `Trainer` otherwise. Set it explicitly to bypass
that inference.

The default maximum VAE KL beta is `0.001`, including the ordinary VAE preset;
explicit beta overrides still take precedence and `negative_elbo` remains an
unweighted diagnostic.

`preset=ddim/vae` trains on the same 10.67M-profile pool as the
`profile_reconstruction` presets (`data/profile_pairs=ten_m_ddim`, which is
`ten_m` with the held-out split capped at 512 profiles for the trainer's
representation-space validation and rank-zero decode cohort). Its frozen source
VAE is `10M_vae_smaller_beta_16ep_verified/model.pth`, and `model/ddim=ten_m`
widens the layout-conditioning vector to that corpus's 21 fields. Those three
choices name one schema and only move together; a mismatch is rejected at
startup rather than silently truncating the layout.

`preset=ddim/deterministic` trains the same posterior-space denoiser
architecture as `preset=ddim/vae` over the same pool, but against a frozen
**deterministic** `profile_reconstruction/autoencoder` checkpoint (no
VAE/posterior stage required). It ships with
`model.architecture.deterministic_checkpoint_path: null`, so every run names
its source checkpoint explicitly. The
wandb text-decode monitor and CLI evaluation (`src.edit_regen.evaluate`) are
not implemented for this variant yet — a rank-zero monitor step raises
`NotImplementedError` if `trainer.report_to` includes `wandb`; run with a
`report_to` that omits it. Representation-space validation metrics (loss,
mean/std drift, sliced Wasserstein distance) still run normally.

## The replacement recipe

`preset=regen/base` trains the fixed profile-conditioned recipe on documents
with independently sampled 10M profiles (`data/conditioned=templates` by
default; `natural_500k` for DCLM documents, `natural_templates` for both). A
replacement has its own token length, so source and target documents do not
align; the model reads each document once at one position per token, scores
the copy gate at each token's state, and expands each edit span's token states
into `model.architecture.upsample_factor` CTC frames apiece (`frame_expand`),
which a PAD-blank CTC scores against the replacement. A replacement may
therefore be up to the factor times as long as its span, without the backbone
carrying a position per frame. PAD is also the CTC blank, so the objective
adds one matrix and no embedding row or output head.

```bash
bash bash_scripts/train.bash preset=regen/base experiment_name=regen_templates
```

The caches are built to the same bound: a document whose replacement in any
field needs a larger factor is dropped by the builder, the manifest records
`upsample_factor` and `max_required_upsample_factor`, and a cache needing a
larger factor than the model has is rejected at startup rather than filtered
or truncated.

### Detection first, replacement after

`preset=regen/detection` trains the same stack on the same data with the CTC
term dropped (`trainer.lambda_token=0`) and `model/trainable=loras_copy_gate`:
the gate and the decoder LoRAs learn which source tokens are a replacement, and
nothing reads the frames, so `frame_expand` stays at the stacked identities it
was initialized to and out of the optimizer. The CTC dynamic program is skipped
rather than run and weighted by zero, and the in-loop replacement diagnostic is
skipped with it -- only the `valid_detect*` groups are reported. A run with
`lambda_token=0` that still selects a trainable `frame_expand` is refused:
`ddp_find_unused_parameters: false` cannot tolerate a parameter that never
receives a gradient.

```bash
bash bash_scripts/train.bash preset=regen/detection
bash bash_scripts/train.bash preset=regen/base \
  model.architecture.pretrained_ckpt_path=outputs/regen/regen_detection/best_validation
```

The second command is the full objective warm started from the first: a
detection checkpoint carries every non-base component, `frame_expand` included
at its untrained identities, so it restores into the full recipe without a key
or metadata mismatch and the CTC head resumes from the same point a fresh run
would start at.

`model/trainable=fresh_loras_copy_gate` is the same detection stage on restarted
adapters: the reconstruction stage's LoRA is merged into Qwen's dense
projections and detection begins at an exact zero update instead of inheriting a
reconstruction-shaped direction. The merged base is not written to the
checkpoint -- it is reproduced by replaying that merge -- so every run that
continues from such a checkpoint keeps both `initialization_ckpt_path` and a
`fresh_loras` group, and the trained adapters are loaded over the restarted ones
afterwards. A fresh-LoRA checkpoint offered to a plain `loras` run is refused
rather than loaded onto the base it was not trained against.

```bash
bash bash_scripts/train.bash preset=regen/detection \
  model/trainable=fresh_loras_copy_gate experiment_name=regen_detection_fresh
bash bash_scripts/train.bash preset=regen/base \
  model/trainable=fresh_loras_heads \
  model.architecture.pretrained_ckpt_path=outputs/regen/regen_detection_fresh/best_validation
```

### Replacement warmup: a random profile as the document

`preset=regen/replacement_warmup` trains the replacement half before any
document is involved. Each row pairs two 10M profiles: the *source* profile,
rendered as `key: value; key: value` text, is the document; the *target*
profile is the conditioning; every source value is an edit span whose CTC
target is the target profile's value for that field, and the key tokens are
copy supervision. Every target is a distinct profile (pair `i` conditions on
the `i`-th entry of a seeded permutation of the pool split), while sources are
drawn with replacement and may recur: what the head has to write is seen once,
what it reads may repeat. The fields both profiles state are shuffled once
per pair in the document, so a value's field has to be read off its key rather
than its position; the encoder is not shuffled and reads the whole target
profile in schema order, as the reconstruction stage trained it and as
`regen/base` conditions on it. A source that agrees with the target on any
shared field is redrawn (`sex` alone agrees on half of random pairs), so no
span asks the head to write back its source. Only the decoder LoRAs and
`frame_expand` train (`model/trainable=loras_frame_expand`); the gate terms are
off (`trainer.lambda_copy=0`, `trainer.lambda_edit=0`), and a trainable
`copy_gate` under those weights is refused, since nothing would supervise it.

The document uses the spaced grammar on purpose: Qwen3's BPE merges the
compact grammar's colon into an alphabetic value (`given_name:Maria` is
`':M' 'aria'`), which would pull the colon into every such edit span, while
`": "` starts the value on a token of its own. A field whose target value
needs more than `model.architecture.upsample_factor` CTC frames per source
token is dropped from both renderings and the pair kept (rejecting the pair
instead would discard a third of them at factor 2); the manifest counts those
under `skipped.field_<key>`. The encoder side keeps the pool's compact grammar.

```bash
bash bash_scripts/regen/precompute_replacement_warmup.bash --workers 64
bash bash_scripts/train.bash preset=regen/replacement_warmup
bash bash_scripts/train.bash preset=regen/init_warmed_up
```

The cache is 10,000,000 train and 10,000 validation pairs by default
(`--train-pairs`, `--validation-pairs`), about 6.7 kB per pair; a split cannot
ask for more pairs than the pool split has profiles (~14M train with the
anglophone rows). Validation pairs use only the pool's held-out split, like the
template cache's validation documents.

The warmup's in-loop validation is `trainer.replacement_validation=warmup`:
every `replacement_eval_steps` steps, rank zero decodes the gold spans of the
first `replacement_eval_samples` validation pairs and reports, under `eval/`,
`field_acc` (exact decoded text), `field_acc_changed` (the same over spans
whose target differs from the source, since two random profiles often agree on
`sex` or `region`), `length` (decoded token count equal to the target's),
`length_ratio`, `formatting` (mined-template validity of the predicted
identifier values against `trainer.replacement_format_inventories`) next to
`formatting_reference`, the same check on the gold values -- the inventory's
coverage ceiling, not a constant one -- and `ctc_loss` over the cohort. The
per-field breakdowns sit in W&B sections of their own, `eval_field_acc/<field>`,
`eval_field_acc_changed/<field>`, `eval_length/<field>`,
`eval_formatting/<field>` and `eval_formatting_reference/<field>`, since W&B
groups panels by the text before the first slash. Nothing is selected: the stage
ends with its final `model.pth`, and `preset=regen/init_warmed_up` is
`regen/base` with `model.architecture.pretrained_ckpt_path` pointing at it. The
warmup checkpoint carries every non-base component, the copy gate included at
the initialization it never trained, so it restores into `loras_heads` without
a key or metadata mismatch, the way a detection checkpoint does. Adding
`model/trainable=full_decoder_heads` extends it to full fine-tuning instead:
the warmup's adapters are restored first and then folded into the dense
projections, the way `regen/base` folds the reconstruction import.

### CTC reconstruction: the (V)AE trained on the pairs

`preset=profile_reconstruction/ctc_ae` and `ctc_vae` train the reconstruction
stack from scratch on the objective it will serve, instead of on the CE canvas
decoder: the same `ProfileConditionedQwen3RegenLM`, with the pretrained
ModernBERT encoder, a fresh projector, fresh rank-64 LoRAs and `frame_expand`
all trainable (`model/trainable=ctc_ae`), reads `[projected latent | source
profile]` over the replacement warmup's profile pairs and is scored with
PAD-blank CTC on the value spans alone -- the targets are the conditioning
profile's values, keys are never supervised, and there is no canvas
embedding. `ctc_vae` adds `model/vae=base` and trains the posterior too
(`model/trainable=ctc_vae`) on sampled latents, with the CE VAE's KL term and
beta schedule. The recipes (`trainer/profile/ctc_ae`, `ctc_vae`) inherit the
autoencoder's learning rates and output directory and set the VAE campaign's
schedule (ten epochs, global batch 256, a checkpoint per epoch) plus
`trainer.replacement_loss_reduction=profiles`: the CTC term is each profile's
summed span NLL averaged over profiles, as the CE VAE's reconstruction term is,
so `vae_kl_beta_max` means the same thing here. No `initialization_ckpt_path`
is needed or read; the in-loop validation is the warmup's, under the `eval*`
groups.

```bash
bash bash_scripts/train.bash preset=profile_reconstruction/ctc_vae
bash bash_scripts/train.bash preset=regen/base \
  model.architecture.pretrained_ckpt_path=outputs/profile_reconstruction/10M_ctc_vae/model.pth \
  experiment_name=regen_init_ctc_vae
```

The second command is the handoff. The checkpoint is a
`profile_conditioned_regen` checkpoint like the warmup's, so `regen/base`
restores it through `pretrained_ckpt_path` (a `ctc_vae` checkpoint attaches its
posterior frozen at load time and conditions on the mean; a `ctc_ae` one has
none), and the `initialization_ckpt_path` the base preset names is ignored as
it is for `regen/init_warmed_up`. The two-phase reconstruction evaluator does
not apply to these runs: there is no canvas to decode.

### Naive baseline: no profile at all

`preset=regen/naive_ctc` is the ablation of the conditioning. It selects
`model/architecture=non_conditioned_regen_qwen3` (`NonConditionedQwen3RegenLM`,
a subclass of the conditioned model) with the same backbone, LoRA rank,
trainable heads (`loras_heads`), recipe (`trainer/regen=base`) and data
(`data/conditioned=templates_ignore_personas_v4`), but no `model/encoder`,
`model/projector` or `initialization_ckpt_path`: the decoder reads the document
alone, nothing is prepended, and the batch carries no encoder tensors (the
caches' encoder column is dropped at collation). Without the target profile the
replacement head can only learn the marginal of the values, so the run measures
what detection and replacement owe to the conditioning. Its checkpoint is a
`non_conditioned_regen` checkpoint that restores only into this architecture,
and the same evaluation commands apply with `preset=regen/naive_ctc`.

```bash
bash bash_scripts/train.bash preset=regen/naive_ctc
python -m src.edit_regen.evaluate preset=regen/naive_ctc evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/regen/regen_naive_ctc/model.pth
```

### Text-profile conditioning: the profile in the row

`preset=regen/text_profile_ctc` conditions without an encoder: it selects
`model/architecture=text_profile_conditioned_regen_qwen3`
(`TextProfileConditionedQwen3RegenLM`, a subclass of the conditioned model) with
the same backbone, LoRA rank, `loras_heads` and `trainer/regen=base`, and the
target profile is rendered as text -- the 10M pool's rendering, 21 fields in
schema order, `key:value; key:value` -- tokenized by the decoder's own tokenizer
and placed before the document in the same row, closed by EOS:
`[profile tokens, EOS, document tokens, EOS]`. The bidirectional decoder reads
the whole row; the copy gate, its losses, the counts and `generate` read only the
positions after the row's first EOS, so the profile is context and never a
target, `generate` returns the document alone, and `edit_spans`/`pii_positions`
keep their document coordinates. No `model/encoder`, `model/projector` or
`initialization_ckpt_path`.

This layout needs its own cache generation,
`data/conditioned=templates_ignore_personas_v4_text_profile` (the v4
ignore-personas documents and profiles, rebuilt with `--text-profile`): rows carry
the prefix inside `input_ids`, `-100` labels over it, `profile_length`, and no
ModernBERT column, and only `CachedTextProfileTemplateDataset` reads them (the
data bundle refuses a text cache under any other ReGen, and vice versa). At
evaluation the detection benchmarks prepend the drawn 10M pool profile's stored
Qwen ids the same way. Its checkpoint is a `text_profile_conditioned_regen`
checkpoint that restores only into this architecture; the matched/shuffled
conditioning control does not apply (there are no encoder tensors to swap).

```bash
bash bash_scripts/regen/precompute_template_profiles.bash --workers 64 --ignore-personas \
  --text-profile --output data/profile_conditioned_templates/openpii_privasis_en_ignore_personas_v4_text_profile
bash bash_scripts/train.bash preset=regen/text_profile_ctc
python -m src.edit_regen.evaluate preset=regen/text_profile_ctc evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/regen/regen_text_profile_ctc/model.pth
```

`preset=regen/text_profile_ctc_upsample10` is the same run with ten CTC frames
per source token instead of two
(`model/architecture=text_profile_conditioned_regen_qwen3_upsample10`,
`data/conditioned=templates_ignore_personas_v4_text_profile_upsample10`). The
factor bounds how long a replacement may be relative to the span it replaces,
and the builder drops a document whose widest replacement exceeds it: at 2 that
cost 193,392 documents (14% of the matches), which the factor-10 cache keeps.
Everything else is identical -- the profiles a document draws and how it renders
come from per-document seeds, so the two caches agree row for row on the
documents both hold. `frame_expand` is `hidden x upsample_factor*hidden`, so a
checkpoint from one factor does not restore into the other.

```bash
bash bash_scripts/regen/precompute_template_profiles.bash --workers 64 --ignore-personas \
  --text-profile --upsample-factor 10 \
  --output data/profile_conditioned_templates/openpii_privasis_en_ignore_personas_v4_text_profile_upsample10
bash bash_scripts/train.bash preset=regen/text_profile_ctc_upsample10
```

`preset=regen/text_profile_ctc_multilingual` is that same factor-10 run over
every language the template shards carry, not English alone
(`data/conditioned=templates_multilingual_ignore_personas_v4_text_profile_upsample10`,
built with `--language all`). Privasis is English throughout; OpenPII is 30
languages and only 163,740 of its 1.31M rows are English, so the corpus grows
from 1.37M documents to roughly 2.5M and the model sees non-Latin scripts and
non-English name, address and date conventions. The language filter is the only
difference -- same algorithm, same row layout, same reader -- and the profiles
are still drawn uniformly over the pool and its generated anglophone subset, so
a document's language does not constrain the identity it is rewritten to. The
manifest's `statistics.<split>.documents_language_<code>` is the per-language
tally the build wrote.

```bash
bash bash_scripts/regen/precompute_template_profiles.bash --workers 64 --language all \
  --ignore-personas --text-profile --upsample-factor 10 \
  --output data/profile_conditioned_templates/openpii_privasis_multilingual_ignore_personas_v4_text_profile_upsample10
bash bash_scripts/train.bash preset=regen/text_profile_ctc_multilingual
```

### Template documents

`data/conditioned=templates` trains the same recipe on the OpenPII and
Privasis-Zero placeholder templates (`/storage4/scronion/dataset_templates`,
English, `possible_leak=false`) filled with independently sampled 10M profiles;
`natural_templates` concatenates them with the DCLM documents. The subject
persona's placeholders (`FULL_NAME`, `EMAIL`, `PHONE`, the `ADDRESS_*` parts,
`DOB`, the id and card numbers, plus verbatim `AGE`/`SEX`/`IP_ADDRESS`) take the
source profile in the input and the target profile in the target; every other
placeholder (third-party personas, `DATE` without a birth cue, a lone building
number) gets its template value in both, so third-party PII is copy
supervision. Documents are rendered whole with no length cap: Privasis rows run
to thousands of tokens. The mapping, cue and split rules are recorded in the
cache manifest under `templates`.

The profiles are rewritten as they are drawn, never on disk
(`src/edit_regen/data/profiles/synthesis.py`): 3.5M generated
en_GB/en_US/en_CA/en_AU/en_IE profiles are drawn alongside the pool's 10.67M
rows, which are 1.35% anglophone against English benchmarks that are ~100%
UK/US (`--anglophone-profiles 0` draws none), and an `ours` street is redrawn
from its region's Faker lexicon instead of repeating the row's own city, which
it did in every row of that subset. An address layout is drawn once per
annotated address per document rather than once per slot. What each subset
contributed, and how many addresses the shapes were drawn for, is recorded
under `profiles.subsets` and `statistics.*.address_values`. Build it with:

```bash
bash bash_scripts/regen/precompute_template_profiles.bash --workers 64
```

That is the v4 cache, which the `*_v4` tasks and the `templates_v4`,
`templates_single_persona_v4`, `templates_ignore_personas_v4` and
`natural_templates_v4` data groups read. The v3 caches stay trainable through
the unsuffixed tasks and groups: v4 changed what the rendered documents say,
not the row layout or the upsampling contract the reader checks, so
`CachedTemplateProfileDataset` loads either generation and refuses every
earlier one.

A later render mixed IP versions, taking every generation's algorithm up one
(`template-profile-independent-spans-v5`, `template-profile-text-prefix-v2`,
`template-profile-per-persona-v6` and
`template-profile-per-persona-text-prefix-v2`). Half of every subset's
`ip_address` is drawn as a global-unicast IPv6 address rather than the dotted
quad the pool and the generated rows both state, so a cache teaches v6 -> v6
and v4 -> v4 edits instead of v4 only; before it no cache carried a v6 address
anywhere, and a document annotating one had only a v4 address to be rewritten
to. The draw is seeded from the profile's id like every other fabricated value,
so a person is v4 or v6 in every document they appear in and on both sides of a
pair, and the address is written RFC 5952 style with half of them compressing a
zero run to `::`. The directory names were left alone, so a path's `_v4` no
longer tracks the algorithm version; which render produced a cache is in its
manifest under `profiles.subsets.<name>.row_normalizer`, whose chain ends
`+ip-address-v6-half-v1`. Each generation's earlier renders still load, so
caches built before this are trainable side by side with rebuilt ones.

### One surrogate per person: the per-persona cache

`--per-persona` (`template-profile-per-persona-v6`,
`data/conditioned=templates_per_persona_v5`) draws one source and one target
profile for *each person* the document distinguishes, instead of one pair per
document. The other three persona policies all teach against multi-person
consistency: under `--ignore-personas` every name in a document belongs to one
person, and under the default and `--single-persona` the other people are
copied. A generator trained on those learns to write one identity per document.

The people are the ones the annotation names: OpenPII's own numbering, Privasis'
subject, and Privasis' catch-all persona 0 split by the attribute key each value
was found under, so `therapist_name` and `therapist_email` are one person,
`spouse_name` is another, and a key that names no role (`city`, `email_regex`)
is one person per distinct value. Every identity in a document is distinct, and
the person each span belongs to is recorded on `char_spans.persona`; that extra
field is why only `CachedPerPersonaTemplateDataset` reads these rows.

Two further rules make supervised what the v4 caches leave to chance. A
person's two profiles agree on sex, and where the document states a sex both are
drawn from that class, with the sex word itself filled identically on both sides
so it stays a copy anchor rather than an edit that rewrites a pronoun's
antecedent; the classes are `male`, `female` and an open `other`. And a target
value is written in the *source* value's format wherever that is exact -- card
grouping, phone punctuation, postcode spacing, and a date re-rendered in the
source's order, separators and month spelling
(`src/edit_regen/data/formats.py`) -- so "keep the document's conventions" has
training signal at all; where the two shapes are incompatible the target keeps
its own and the manifest counts the fallback. A target repeating any of its
source's rendered values is redrawn, up to `max_target_redraws`.

None of this is an inference-time mechanism. The model reads a document and
writes its replacements itself; the pool, the persona rule, the sex table and
the format rules exist only to build the targets it is trained on.

```bash
bash bash_scripts/regen/precompute_template_profiles.bash --workers 64 --per-persona \
  --output data/profile_conditioned_templates/openpii_privasis_en_per_persona_v5
bash bash_scripts/regen/precompute_template_profiles.bash --workers 64 --per-persona \
  --text-profile --output data/profile_conditioned_templates/openpii_privasis_en_per_persona_v5_text_profile
bash bash_scripts/train.bash preset=regen/naive_ctc \
  data/conditioned=templates_per_persona_v5 experiment_name=regen_naive_ctc_per_persona_v5
bash bash_scripts/train.bash preset=regen/text_profile_ctc \
  data/conditioned=templates_per_persona_v5_text_profile \
  experiment_name=regen_text_profile_ctc_per_persona_v5
```

The manifest records every policy it applied: `templates.persona_policy` (the
key rule, the catch-all labels and what it cannot do), `templates.sex_policy`
and `templates.format_transfer`, with `statistics.<split>.personas`,
`multi_persona_documents`, `max_personas`, `target_redraws`, `sex_fills`,
`sex_conflicts` and `format_transfer_<field>_kept|fallback` as the counts to
read them against.

Because there are no aligned token targets, the Hugging Face evaluation loop
cannot score this recipe. `trainer/regen=base` instead runs
source-coordinate detection on AI4Privacy English validation every
`trainer.replacement_eval_steps` steps and writes the best eligible checkpoint
to `<output_dir>/best_validation` with a `replacement_objective.json` sidecar
recording the objective, upsample factor and decoder; the run's final
`model.pth` gets the same sidecar, so the benchmarks score it under the same
refusal. A threshold whose FPR is at least 0.98 or
whose recall is at most 0.005 is a failed detector and is never eligible, even
when its F1 is high on a PII-dense benchmark. A persistent gate or empty
replacement collapse never truncates the run; each one is appended to
`<output_dir>/quality_warnings.jsonl`. Training logs
`copy_loss`, `edit_loss`, `ctc_loss`, `gate_precision`, `gate_recall` and
`gate_fpr`, with no decoded prediction tables.

Evaluate a trained checkpoint with `evaluation.phase`:

```bash
# Detection over a threshold grid, on the validation task only.
python -m src.edit_regen.evaluate preset=regen/base \
  evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth \
  'evaluation.thresholds=[0.25,0.35,0.5,0.65,0.75]'

# Detection plus end-to-end variable-length regeneration.
python -m src.edit_regen.evaluate preset=regen/base \
  evaluation.phase=paired \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth \
  evaluation.paired_cache=data/profile_conditioned_500k/dclm_500k_v5

# Fixed-threshold detection across the transfer benchmarks.
python -m src.edit_regen.evaluate preset=regen/base \
  evaluation.phase=detection \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth

# One task at a time, so a sweep can run one GPU per benchmark. AI4Privacy
# scores under this phase too, but only when it is named.
python -m src.edit_regen.evaluate preset=regen/base \
  evaluation.phase=detection \
  'evaluation.tasks=[ai4privacy_pii_masking_300k_validation]' \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth
```

`phase=paired` reads the checkpoint's `replacement_objective.json` and refuses
to decode with a different objective or upsample factor than the one it was
trained under. A threshold grid is rejected on any task but English
validation; the frozen 10k holdout runs at 0.5, or at a threshold selected on
validation and passed as `evaluation.selection_json`, over all 10,000 records.
`evaluation.tasks` defaults to the five transfer benchmarks and also accepts
the three AI4Privacy tasks (English validation, the frozen English 10k holdout,
and the six-language validation set); `phase=detection` reports a fixed
threshold on all of them and selects on none.

### Documents with nothing to rewrite

Every corpus here keeps them. A record annotating no PII, or annotating only
types the profile schema has no field for, is a document the editor must copy
unchanged — and it is the only kind on which `fpr` and `off_target_edit_rate`
mean anything, because a document that also holds a real edit has the gate
already primed to rewrite. About 21% of the English AI4Privacy files are such
documents; SPY has almost none, and so has Privasis-Zero (3%) now that it scores
the whole training taxonomy — it annotates the subject's own name in nearly
every record, and a name is a type the editor rewrites.

They used to be dropped by AI4Privacy and SPY (and partly by Privasis), which
made the reported false-positive and off-target rates optimistic on every one of
those tasks and not comparable between them. Results produced before this change
are on smaller, positives-only record sets.

The only records any loader still drops are those it cannot read — 0.3–0.7% of
the English AI4Privacy files, where upstream placeholder substitution leaked
into a value whose offsets still point at the rendered text. Drops are reported
per reason as `dataset.skipped_reasons`, and what was kept as
`dataset.record_kind_counts` (`targeted` / `untargeted_only` / `no_pii`), so a
filter that moves shows up in the artifact instead of silently redefining a
benchmark between two runs that look comparable.

`AI4PrivacyEvalDataset(..., keep_negatives=False)` reproduces the old behaviour
if an old number has to be reconstructed.

### The frozen English holdout

Once edit-free documents are evaluation records, a flat `num_samples: 10000` cap
cuts a mixture whose composition nobody chose. `ai4privacy_english_10k_holdout`
pins both halves instead: 10,000 records carrying targeted PII plus the 2,663
edit-free documents in the same prefix of `1english_openpii_30k.jsonl`, 12,663
in total. Its membership is a list of source record ids in `config/benchmarks/`,
so a taxonomy change moves how a record is scored and never which records are
scored; `evaluation.num_samples` is refused, and the detection phase checks the
loaded task still holds exactly 10,000 targeted records.

It replaces `ai4privacy_pii_masking_300k_english_10k`, which is gone. That task
held the same 10,000 targeted records and none of the negatives, so its
precision, recall and per-type recall carry over unchanged while its `fpr` and
`off_target_edit_rate` do not.

Rebuild the manifest — deliberately, understanding that the resulting numbers
are on a different record set — with:

```bash
python -m src.edit_regen.data.commands.build_ai4privacy_benchmark --force
```

If the taxonomy gains a field, the pinned records stay the same but some
`untargeted_only` ones become `targeted`; the loader warns, and the realized
composition is reported as `dataset.record_kind_counts`.

## The autoregressive profile baseline

`preset=profile_lm/smollm_135m` is the unconditioned counterpart of everything
else here: `HuggingFaceTB/SmolLM-135M`, fine-tuned from its published weights on
the 10.67M-profile pool with ordinary teacher forcing and causal attention. One
profile is one row, framed `[BOS] key:value; key:value ... [EOS]` in the pool's
own compact grammar, and every token is supervised. There is no encoder,
projector, posterior, LoRA or `model/trainable` group: every parameter trains,
and `model.pth` save/resume works through the plain tensor-dump path.

**Each profile's key order is its own draw.** The permutation is taken at cache
build time from a stream keyed by `(key_order_seed, subset, source_index)` --
the same rule `replacement_warmup` uses -- so the corpus holds ten million
distinct orderings instead of one and a value's field has to be read off its
key rather than off its position. `--key-order schema` builds the ablation, the
same corpus in schema order, into its own directory.

```bash
bash bash_scripts/regen/precompute_profile_lm.bash --workers 64
bash bash_scripts/train.bash preset=profile_lm/smollm_135m
```

The recipe is one pass and not a knob to tune upward: the corpus is 2.50B
SmolLM tokens (measured over the built cache: 245.7 tokens/profile over
`profiles`, 217.2 over `mockaroo_profiles`) against 134.5M parameters, which is
18.6 tokens per parameter where Chinchilla-optimal is about 20. Global batch
1024 sequences (~242k tokens) puts the run at 10,326 optimizer steps; peak LR 3e-4 is the
usual tenth of SmolLM's own 3e-3 pretraining peak, cosine to zero after a 2%
warmup, with `adam_beta2: 0.95` and `weight_decay: 0.1`. Nothing is packed:
profiles run ~246 +/- 15 tokens, so `train_sampling_strategy: group_by_length`
over the cache's recorded lengths already leaves almost no padding.

Unlike the ReGen recipes, the Hugging Face evaluation loop *can* score this
objective, so held-out `eval_loss` is wired up on its own cadence
(`trainer.eval_steps`). What it cannot say is whether the samples are profiles
at all, which is the separate in-loop sampling validation: every
`trainer.generation_eval_steps` steps rank zero draws
`trainer.generation_eval_samples` profiles from the `[BOS]` prompt at
`trainer.generation_temperature` (1.0 by default, because diversity and
marginal fidelity only mean anything at the learned distribution) and scores
them against a fixed cohort of real held-out profiles.

Because the corpus has no canonical key order, the flag the run is judged on is
`eval/unordered_strict_valid`, not the canonical `strict_valid`, which is zero
by construction; `eval/ordered_keys` is the diagnostic that says whether the
model collapsed back onto schema order. Every checker-dependent rate is
reported beside the same rate on the reference cohort --
`eval_field_format/<field>` next to `eval_field_format_reference/<field>` --
so an inventory that does not cover a field reads as its coverage ceiling
rather than as a model failure.

Sampling a trained checkpoint takes no dataset task: the model is its own
prior. `evaluation.profile_lm.samples_path` keeps every generation in an Arrow
corpus (`PROFILE_LM_GENERATION_SCHEMA`: the text, the parsed keys and values,
each validity flag and the per-row memorization verdict) rather than only the
aggregate, so field correctness and diversity can be re-examined without
sampling again.

```bash
python -m src.edit_regen.evaluate preset=profile_lm/smollm_135m \
  evaluation.target_ckpt_path=outputs/profile_lm/<run>/model.pth \
  evaluation.profile_lm.num_samples=50000

# Or shard the cohort across every allocated GPU; the shards merge.
sbatch bash_scripts/cispa_run.bash bash_scripts/profile_lm_generate_multigpu.bash \
  preset=profile_lm/smollm_135m \
  evaluation.target_ckpt_path=outputs/profile_lm/<run>/model.pth \
  evaluation.profile_lm.num_samples=100000 \
  evaluation.profile_lm.samples_path=evaluation_outputs/<run>/generated_profiles.arrow

# Then reduce the shards' metrics documents into the unsharded answer. The
# corpora need no merge: pyarrow reads the shard files as one dataset.
python -m src.edit_regen.evaluation.profile_lm merge \
  --shards 'evaluation_outputs/<run>/profile_lm_generation_metrics.shard-*.json'
```

Each shard takes a contiguous slice of the cohort and carries its index in the
unsharded cohort on every row, and each calibrates against the *whole*
reference cohort, which is CPU-only -- so the shards share a calibration
identity, merge into exactly the unsharded numbers, and a failed rank is
re-runnable alone by repeating its `shard_index`/`shard_count` pair. Merging
shards from two checkpoints is refused.

## Layout

```text
config/
├── run/                        # Hydra's configuration root
│   ├── train.yaml              # training command
│   ├── evaluate.yaml           # every evaluator's options, under `evaluation`
│   ├── _hydra.yaml             # Hydra behaviour + default experiment_name
│   ├── preset/                 # complete run bundles
│   │   ├── regen/{base,detection,ignore,naive_ctc,text_profile_ctc{,_upsample10},
│   │   │          replacement_warmup,init_warmed_up}.yaml
│   │   ├── ddim/{vae,deterministic}.yaml
│   │   ├── profile_lm/smollm_135m.yaml
│   │   └── profile_reconstruction/{base,autoencoder,vae,ctc_ae,ctc_vae}.yaml
│   ├── model/
│   │   ├── architecture/       # Python model + tokenizer implementation
│   │   ├── backbone/           # pinned pretrained checkpoint
│   │   ├── encoder/            # profile encoder
│   │   ├── projector/          # LLM-space projector
│   │   ├── vae/                # Gaussian posterior
│   │   ├── ddim/               # posterior-space diffusion
│   │   ├── lora/               # frozen-decoder LoRA rank
│   │   └── trainable/          # which parts get gradients
│   ├── trainer/
│   │   ├── _common.yaml        # settings every recipe family shares
│   │   ├── regen/{base,replacement_warmup}.yaml
│   │   ├── profile/{base,autoencoder,vae,ctc_ae,ctc_vae}.yaml
│   │   ├── profile_lm/base.yaml
│   │   └── ddim/{base,deterministic}.yaml
│   └── data/
│       ├── profile_pairs/{ten_m,ten_m_ddim,ten_m_sampled_canvas,ten_m_smoke,one_m}.yaml
│       ├── profile_lm/{ten_m,ten_m_smoke}.yaml
│       └── conditioned/{natural_500k,templates,templates_ignore_personas,templates_single_persona,
│                        natural_templates,replacement_warmup,replacement_one_m}.yaml
│                       (+ *_v4 siblings, templates_ignore_personas_v4_text_profile
│                        {,_upsample10}, templates_multilingual_ignore_personas_v4
│                        _text_profile_upsample10, templates_per_persona_v5{,_text_profile})
└── tasks/                      # low-level dataset task catalog
    ├── ten_m_profiles.yaml     # the 10.67M-profile pool, both subsets
    ├── profile_lm.yaml         # the same pool as plain autoregressive SmolLM rows
    ├── natural_profiles.yaml   # 10M profiles rendered into DCLM documents
    ├── template_profiles.yaml  # 10M profiles rendered into OpenPII/Privasis templates
    ├── replacement_warmup.yaml # 10M profile pairs, the source profile as the document
    ├── regen_eval.yaml         # Privasis-Zero, SPY, AI4Privacy benchmarks
    └── privasis.yaml           # membership-inference text corpora
```

The distinction between neighbours: a `model/backbone` config identifies a
pretrained checkpoint, `model/architecture` selects the Python implementation in
`src/edit_regen/models/` (`profile_conditioned_regen_qwen3` and its two
stack-free subclasses `non_conditioned_regen_qwen3` and
`text_profile_conditioned_regen_qwen3` are three architectures on one
backbone), a `data/` config selects training data and sampling
policy, and `tasks/` holds the paths and constructor settings for individually
loadable tasks. The pool cache is built by
`bash_scripts/regen/precompute_10m_profiles.bash`, the template cache by
`bash_scripts/regen/precompute_template_profiles.bash`, the profile-LM cache by
`bash_scripts/regen/precompute_profile_lm.bash`; the natural-document cache is
built outside this repository and read as-is. Evaluation is a root command
because it can select across data groups.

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
  - override /data/profile_pairs: ten_m_sampled_canvas
  - _self_

experiment_name: my_variant
```

## Run names and outputs

The default name is derived from the four selected components:

```text
profile_encoding__qwen3_0_6b__ten_m_profiles__autoencoder
```

It controls both the Hugging Face run name and the output directory; a preset
usually sets a literal `experiment_name` instead. Each completed training run
writes `saved_config.json`, `resolved_config.yaml`, and the canonical checkpoint
`model.pth` there.

`evaluate.yaml` is the one root config every evaluator composes. It has no
default preset and derives `evaluation.target_ckpt_path` from
`${trainer.output_dir}`, so evaluating a run means composing it with the same
`preset=` (and the same `experiment_name=` if a script injected one). ReGen and
DDIM options live directly under `evaluation`; the profile-reconstruction
evaluator reads `evaluation.reconstruction`, whose `output_dir` is derived the
same way.

The preset's *model* sections are not what gets built. Before any evaluator
constructs a model, every `model.*` section is replaced by the one in the
`resolved_config.yaml` saved beside `evaluation.target_ckpt_path`, and the
substitution is printed field by field. A run that trained at a different
`upsample_factor`, LoRA rank or trainable set than its preset's default
therefore evaluates as itself, and no eval command has to replay training
leaves on its command line. What the preset still decides is everything
outside `model.*`: which benchmark to score, how it is tokenized, where the
metrics go. Naming a `model.*` override explicitly still wins -- use it for
host-dependent settings such as `model.architecture.attn_implementation`, not
to reconstruct a topology. A checkpoint with no `resolved_config.yaml` beside
it (an export, a hand-copied file) warns and falls back to the composed
preset, which must then match how it was trained.

## Evaluating a profile-reconstruction run

`python -m src.edit_regen.evaluate` covers ReGen, profile-conditioned ReGen, and
the profile DDIM. The `profile_reconstruction/*` presets use a separate,
two-phase command, because the GPU decode and the CPU analysis are worth running
independently:

```bash
# 1. GPU decode, one single-GPU Slurm job per shard. Hydra overrides pass
#    straight through.
python -m src.edit_regen.evaluation.profile_reconstruction decode \
  --shard-rank 0 --shard-count 4 \
  preset=profile_reconstruction/vae \
  experiment_name=<the trained run's experiment_name>

# 2. CPU metrics. Reads the decode manifest, so it needs no preset.
python -m src.edit_regen.evaluation.profile_reconstruction metrics \
  --run-dir outputs/profile_reconstruction/<experiment_name>/reconstruction_eval
```

Phase one writes Arrow shards of decoded token ids, per-profile cross-entropy,
and raw posterior parameters; phase two turns those into the CSV tables under
`reconstruction_eval/metrics/` and installs a `REPORT_INSTRUCTIONS.md` next to
them describing how to write the report. `evaluation.reconstruction.num_profiles`
defaults to 10,000 of the 129,362-row validation split; set it to `null` for the
complete split.

The decode phase deliberately fails closed outside a one-GPU Slurm allocation,
and it ignores the preset's `initialization_ckpt_path`/`pretrained_ckpt_path`
because it restores `evaluation.target_ckpt_path` explicitly.

## Four-window ModernBERT pooling

Select `model.encoder.pooling=windowed_mean` with a ModernBERT mean-pooling
preset to produce four embeddings per profile:

```bash
sbatch bash_scripts/cispa_run.bash bash_scripts/train.bash \
  preset=profile_reconstruction/autoencoder \
  model.encoder.pooling=windowed_mean \
  experiment_name=modernbert_windowed_mean
```

The same override works with `preset=profile_reconstruction/vae`. The default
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

- `VAEProfileEncodingTrainer` requires `model/vae` to be selected, and
  `model/vae` requires that trainer.
- `model.ddim.latent_slots` must equal the source checkpoint's encoder slot
  count: one for `mean`, four for `windowed_mean`. This applies to both VAE and
  deterministic DDIM sources.
- `model.ddim.layout_fields` must equal the field count of the corpus selected
  by `data/profile_pairs` (21 for the 10M pool); the DDIM trainer rejects
  a mismatch at construction (`src/edit_regen/trainer/vae_profile_ddim.py`).
- `model.encoder.freeze_embedding=false` is rejected outright, so no Qwen
  parameter can enter the optimizer.

## Other commands

Precomputation and evaluation take the same selections:

```bash
# The 10.67M profile pool that profile_reconstruction and ddim train on.
bash bash_scripts/regen/precompute_10m_profiles.bash --workers 64

python -m src.edit_regen.evaluate \
  preset=regen/base \
  evaluation.dataset_task=privasis_zero_vanilla_validation

python -m src.edit_regen.evaluate \
  preset=regen/base \
  evaluation.dataset_task=ai4privacy_pii_masking_300k_english_validation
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
