# Configuration

Every setting lives under one of three names:

| | holds | override path |
| --- | --- | --- |
| `model` | what is built — architecture, backbone, and each adapter | `model.architecture.upsample_factor=10` |
| `trainer` | how it is optimized — the recipe | `trainer.learning_rate=3e-5` |
| `data` | what it is trained on | `data/conditioned=templates_multilingual_300k` |

A **preset** bundles one complete choice of all three, plus the adapters that
choice needs. `train.yaml` has no default preset; picking one is normally the
whole command:

```bash
bash bash_scripts/train.bash preset=regen/text_profile_ctc
```

Every preset draws its profiles from the 10.67M-profile pool (21 fields, both
subsets, 50k held out from each). Build that cache first with
`bash bash_scripts/cache/precompute_10m_profiles.bash --workers 64`; the
template and profile-LM caches are built from the same source parquet and check
their split against it.

Individual groups stay overridable on top of a preset, so a one-off variant
never needs a new file:

```bash
bash bash_scripts/train.bash \
  preset=regen/text_profile_ctc \
  data/conditioned=templates_multilingual_300k \
  trainer.learning_rate=3e-5 \
  experiment_name=lr_probe
```

Give any run with direct overrides its own `experiment_name`, or it writes into
another run's output directory.

## Finding the key you want

`list_params` composes the run and prints every path you can type, with its
type, its resolved value, and whether it needs the `+` prefix (see below):

```bash
python -m src.edit_regen.config.list_params preset=regen/text_profile_ctc
python -m src.edit_regen.config.list_params preset=regen/text_profile_ctc --filter steps
python -m src.edit_regen.config.list_params --all          # + inherited HF fields
python -m src.edit_regen.config.list_params --groups       # every group and its options
```

To see the fully resolved config without loading data or a model:

```bash
python -m src.edit_regen.finetune --cfg job --resolve preset=regen/text_profile_ctc
```

### The `+` prefix

Hydra accepts a bare `path=value` override only for a key some selected YAML
file writes. For anything else — most of the Hugging Face trainer surface —
prefix it with `+`:

```bash
+trainer.max_steps=500          # not written by any recipe
+trainer.resume_from_checkpoint=true
+model/lora=rank64              # a group no preset selects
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
| head learning rates | `trainer.decoder_lora_learning_rate`, `trainer.full_decoder_learning_rate`, `trainer.copy_gate_learning_rate`, `trainer.frame_expand_learning_rate` |
| logging cadence | `trainer.logging_steps`, `trainer.prediction_logging_steps` |
| checkpointing | `trainer.save_strategy`, `trainer.save_steps`, `trainer.save_total_limit` |
| W&B on/off | `trainer.report_to` |
| training rows | the task entry's `num_samples` in `config/tasks/` |
| held-out rows scored | `data.eval_num_samples` |
| dataset tasks | `data.tasks`, `data.eval_tasks` |
| decoder LoRA rank | `model.lora.rank` |
| trainable parts | `model.trainable.components` |
| CTC frames per source token (replacement capacity) | `model.architecture.upsample_factor` |
| detection validation cadence | `trainer.replacement_eval_steps`, `trainer.replacement_eval_samples` |
| profile-LM sampling validation | `trainer.generation_eval_steps`, `trainer.generation_eval_samples`, `trainer.generation_reference_samples` |
| profile-LM sampling knobs | `trainer.generation_temperature`, `trainer.generation_top_p`, `trainer.generation_top_k`, `trainer.generation_max_new_tokens` |
| resume a checkpoint | `model.architecture.pretrained_ckpt_path` |

`trainer.global_train_batch_size` is the effective batch across ranks and
accumulation; Python derives `gradient_accumulation_steps` from `WORLD_SIZE` and
rejects non-divisible combinations, so changing cluster size cannot silently
change the intended batch.

`trainer.trainer_class` defaults to `auto`, which picks the trainer from
`model.architecture.llm_name`: `ProfileConditionedReGenTrainer` for the ReGen
architectures, `ProfileLMTrainer` for `profile_lm_*`, and the standard Hugging
Face `Trainer` otherwise. Set it explicitly to bypass that inference.

## The replacement recipe

`preset=regen/text_profile_ctc` trains the fixed recipe on documents with
independently sampled 10M profiles (`data/conditioned=templates_en` by default,
`templates_multilingual` for all 30 languages). A replacement has its own token
length, so source and target documents do not align; the model reads each
document once at one position per token, scores the copy gate at each token's
state, and expands each edit span's token states into
`model.architecture.upsample_factor` CTC frames apiece (`frame_expand`), which a
PAD-blank CTC scores against the replacement. A replacement may therefore be up
to the factor times as long as its span, without the backbone carrying a
position per frame. PAD is also the CTC blank, so the objective adds one matrix
and no embedding row or output head.

The conditioning is the target profile itself, rendered as the 10M pool renders
it -- 21 fields in schema order, `key:value; key:value` -- tokenized by the
decoder's own tokenizer and placed before the document in the same row, closed
by EOS: `[profile tokens, EOS, document tokens, EOS]`. The bidirectional decoder
reads the whole row; the copy gate, its losses, the counts and `generate` read
only the positions after the row's first EOS, so the profile is context and
never a target, `generate` returns the document alone, and
`edit_spans`/`pii_positions` keep their document coordinates. At evaluation the
detection benchmarks prepend the drawn 10M
pool profile's stored Qwen ids the same way, which is why a pool cache and a
template cache have to agree on what a rendered profile says.

```bash
bash bash_scripts/cache/precompute_template_profiles.bash --workers 64
bash bash_scripts/train.bash preset=regen/text_profile_ctc
python -m src.edit_regen.evaluate preset=regen/text_profile_ctc evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/regen/regen_text_profile_ctc/model.pth
```

The caches are built to the same bound: a document whose replacement in any
field needs a larger factor is dropped by the builder, the manifest records
`upsample_factor` and `max_required_upsample_factor`, and a cache needing a
larger factor than the model has is rejected at startup rather than filtered or
truncated. The default is ten. `frame_expand` is
`hidden x upsample_factor*hidden`, so a checkpoint from one factor does not
restore into another.

`preset=regen/text_profile_ctc_multilingual` is the same run over every language
the template shards carry rather than English alone
(`data/conditioned=templates_multilingual`, built with `--language all`).
Privasis is English throughout; OpenPII is 30 languages and only 163,740 of its
1.31M rows are English, so the corpus grows from 1.37M documents to roughly 2.5M
and the model sees non-Latin scripts and non-English name, address and date
conventions. Only the birth cue and the date-format inventory read a row's
language; the profiles are still drawn uniformly over the pool, so a document's
language does not constrain the identity it is rewritten to. The manifest's
`statistics.<split>.documents_language_<code>` is the per-language tally the
build wrote.

```bash
bash bash_scripts/cache/precompute_template_profiles.bash --workers 128 --language all
bash bash_scripts/train.bash preset=regen/text_profile_ctc_multilingual
```

`preset=regen/text_profile_ctc_multilingual_300k` is that run over 300,000 of
the cache's 2,477,661 rows -- the same cache, read at a stride, so no second
build. The stride is the point: the rows are written in source order, all of
OpenPII and then all of Privasis-Zero, so a plain prefix of 300k would be 100%
OpenPII and 12% English, while the stride holds the corpus split (52/48) and
every language's share to within a twentieth of a point. `even_stride: true` on
the task is what asks for it; a count is a prefix everywhere else, which is
what a homogeneous cache wants.

```bash
bash bash_scripts/train.bash preset=regen/text_profile_ctc_multilingual_300k
```

### Ablations of `ip_regen_lora`

`preset=regen/ablation/<name>` is `preset=regen/ip_regen_lora` with one thing
changed, run under `experiment_name=ip_regen_lora_<name>`:

| preset | what changes |
| --- | --- |
| `causal` | `model.architecture.attention_mode: causal`: the stock causal mask, so a token's gate and frames see the profile and the document up to that token only |
| `frames3`, `frames5` | 3 or 5 CTC frames per source token instead of 10, on caches built at that factor (`data/conditioned=templates_multilingual_ip_upsample{3,5}`) |
| `left_to_right_ce` | `model.architecture.replacement_objective: left_to_right_ce`: a span's frames hold its replacement from the first frame on and PAD in the frame after it as the stop, trained with cross entropy and decoded up to the first PAD; later frames are unsupervised |
| `unconditioned` | `non_conditioned_regen_qwen3` on the same rows with the profile prefix cut off (`profile_prefix: false` on the task, `data/conditioned=templates_multilingual_ip_no_profile`) |
| `loss_copy<c>_edit<e>` | the loss weights, token weight 1: copy = edit in {0.1, 0.5, 1, 2, 5, 10}, and copy 0.1 with edit in {0.1, 0.5, 5, 10}; copy 0.1 with edit 2 is `ip_regen_lora` itself |
| `qwen3_4b` | `model/backbone=qwen3_4b`, 2 rows per device rather than 8 at the same global batch |
| `qwen3_4b_full` | the same backbone at 8 rows per device, for 80 GB GPUs (H100s), trained to the end of its schedule |

Only the frame factors need caches of their own. A left-to-right target needs
no more frames than its CTC target, so every factor-10 row fits it, and
Qwen3-4B's tokenizer is byte-identical to 0.6B's. Factor 3 keeps about 97% of
the documents and factor 5 about 99.8% (measured on the factor-10 IP cache).
The four builds are below.

The attention mode and the replacement objective are recorded in the checkpoint
(`qwen_attention_mode`, `objective`) and compared on restore, so a causal or
left-to-right checkpoint never restores into the recipe's model or the reverse,
and the Hub export refuses both.

```bash
for factor in 3 5; do
    bash bash_scripts/cache/precompute_template_profiles.bash --workers 128 \
        --language all --upsample-factor "$factor"
    bash bash_scripts/cache/precompute_template_profiles.bash --workers 32 \
        --language all --insert-ip --sample-documents 100000 --upsample-factor "$factor"
done
bash bash_scripts/train.bash preset=regen/ablation/causal
```

### `benchmaxx`: the v2 templates and profiles

`preset=regen/benchmaxx` is `ip_regen_lora` on another data group,
`templates_multilingual_benchmaxx`. That group is built with
`--mixture benchmaxx` from `/storage4/scronion/dataset_templates_v2` and
`/storage4/scronion/dataset_training_v2`, with the same rows, splits and draws
as v7. The differences:

- **More edits.** The types v2 promoted out of `kept_pii` are edits: USERNAME,
  URL, OCCUPATION, EMPLOYER, GENERIC_ID, and ACCOUNT_NUMBER/IBAN (written from
  `iban`). ORGANIZATION stays copy.
- **Longer profile prefix.** It states the six new fields after v7's 21
  (`contracts.BENCHMAXX_PROFILE_SCHEMA`).
- **Own IP top-up.** Its 100k IP-inserted templates are drawn from the v2
  corpora, and its held-out IP split now logs every field's rewrite as well as
  detection: `valid_ip_replace_exact/<field>` and
  `valid_ip_replace_token_error/<field>`, next to
  `valid_ip_detect_pii_recall/<field>`.

The build refuses templates without `template_version: 2`.

`data.mixture: benchmaxx` (`contracts.MIXTURES`) carries this through every
benchmark:

- **New types are edits there too.** The in-loop AI4Privacy validation that
  picks the checkpoint, and every detection task, score the new types as
  edits. AI4Privacy's `USERNAME`, SPY's `URL`/`USERNAME` and Privasis-Zero's
  `USERNAME`/`URL` reach `valid_detect_pii_recall/<type>`, not the
  off-target rates.
- **Same profile schema.** Benchmarks condition on
  `config/benchmarks/conditioning_profiles_benchmaxx.json`: the same 512
  identities as v7's cohort, each with its six v2 fields.
- **Evaluation follows the run.** It takes `data.mixture` from the run's
  `resolved_config.yaml`, so a checkpoint is scored under the mixture it
  trained on whatever preset composes the command. Naming `data.mixture` on
  the command line overrides it.
- **Mismatches are refused.** A template cache records its mixture and
  refuses a run that names another.

```bash
BENCHMAXX=(--mixture benchmaxx --language all
    --templates-root /storage4/scronion/dataset_templates_v2
    --profile-root /storage4/scronion/dataset_training_v2)
bash bash_scripts/cache/precompute_template_profiles.bash --workers 128 "${BENCHMAXX[@]}"
bash bash_scripts/cache/precompute_template_profiles.bash --workers 32 "${BENCHMAXX[@]}" \
    --insert-ip --sample-documents 100000
bash bash_scripts/train.bash preset=regen/benchmaxx
```

### `multiperson`: four target profiles in the prefix

`preset=regen/multiperson` is `ip_regen_lora` on
`data/conditioned=templates_multilingual_persons_ip` with
`model.architecture.prefix_profiles: 4`: profile k is what the document's k-th
person is rewritten towards. `preset=regen/multiperson_qwen3_4b_full` is that
run on Qwen3-4B for 80 GB H100s, at 4 rows per device (its rows are about
1.9x as long), validating every 1000 steps, on two nodes to fit the one-day
limit:

```bash
sbatch --nodes=2 bash_scripts/slurm_run.bash bash_scripts/train.bash \
    preset=regen/multiperson_qwen3_4b_full
```

### Template documents

The corpus is the OpenPII and Privasis-Zero placeholder templates
(`/storage4/scronion/dataset_templates`, `possible_leak=false`) filled with
independently sampled 10M profiles. Documents are rendered whole with no length
cap beyond Qwen3's positions: Privasis rows run to thousands of tokens.

Every document is read as one person's. A placeholder of a mapped type
(`FULL_NAME`, `EMAIL`, `PHONE`, the `ADDRESS_*` parts, `DOB`, the id and card
numbers, plus verbatim `AGE`/`SEX`/`IP_ADDRESS`) takes the source profile's
value in the input and the target profile's in the target, whichever persona the
corpus attributed it to; a placeholder the 10M schema has no field for (`TIME`,
a `DATE` with no birth cue) takes its template value in both, which is copy
supervision. The mapping, cue and split rules are recorded in the cache manifest
under `templates`.

Three things about a document are drawn rather than copied, each once per
document and each applied to *both* sides of the pair -- a source and a target
of different shapes would not fit the frame-expanded span the CTC target decodes
from:

* **an address layout per annotated address.** The profile states its whole
  address and the template composes what it wants out of it: a bare street, a
  building number, a street with its city, a four-part postal block. The first
  cache rendered all 1.2M of its ADDRESS edits one way and scored 0.025 on an
  AI4Privacy benchmark whose addresses are mostly a bare street. The layouts and
  their weights are in `templates.address_shapes`, the mix actually drawn in
  `statistics.*.address_shape_<index>`.
* **whether the state is written short.** The pool always writes
  `New South Wales` and the English benchmarks almost always write `NSW`, and
  nothing but a lookup connects them
  (`src/edit_regen/data/templates/subdivisions.py`, official codes for the
  regions that have them, and a redundant `Provincie`/`Kanton`/`Region` dropped
  where they do not). 40% of documents ask for the short form; a state with no
  short form is written in full whatever the draw said.
  `statistics.*.state_shortened` against `state_slots`.
* **a birth-date layout**, out of six numeric ones and the ten its language
  writes (`17. Mai 1992`, `17 de mayo de 1992`, `1992年5月17日`). The profile
  keeps the pool's own rendering, so the edit is "re-render this date the way
  this document writes dates". A date neither rendering parses leaves both sides
  verbatim (`statistics.*.date_format_fallback`).

The profiles are rewritten as they are drawn, never on disk
(`src/edit_regen/data/profiles/synthesis.py`): an `ours` street is redrawn from
its region's Faker lexicon instead of repeating the row's own city, which it did
in every row of that subset; six cities in ten are redrawn from a
population-weighted GeoNames gazetteer of the row's own country; and half of
every subset's `ip_address` is drawn as a global-unicast IPv6 address rather
than the dotted quad the pool states, so a cache teaches v6 -> v6 and v4 -> v4
edits instead of v4 only. The draws are seeded from the profile's id, so a
person renders the same way in every document they appear in and on both sides
of a pair. What each subset contributed is under `profiles.subsets`.

The address is the one thing never rewritten: a profile states the whole address
the pool gave it, restated `postcode, city, country` included, and the parts a
document wants are cut out of it at render time
(`profiles.pool.address_body`). That is what keeps the profile a training row
reads identical to the profile an evaluation draws from the pool cache.

The build names its own directory from the options that differ from the
defaults, so the commands above pass no `--output`: `--language all` gives
`openpii_privasis_multilingual_v7`, `--renders-per-document 4` appends `_x4`,
`--upsample-factor 6` appends `_upsample6`. Accept a cache before training on
it:

```bash
bash bash_scripts/cache/check_template_cache.bash \
  data/profile_conditioned_templates/openpii_privasis_en_v7
```

It reads the cache's own validation split and its manifest and reports one row
per property the mixture predicts -- the street/building-number split, the
birth-cue promotion rate per language, the date-format spread, the shares of
states written short, countries written as a code and postcodes carrying a
letter, the gazetteer share of rendered cities, and the dropped documents --
exiting non-zero on the first that falls outside its band.

Because there are no aligned token targets, the Hugging Face evaluation loop
cannot score this recipe. `trainer/regen=base` instead runs
source-coordinate detection on AI4Privacy English validation every
`trainer.replacement_eval_steps` steps and writes the best eligible checkpoint
to `<output_dir>/best_validation` with a `selection.json` recording the
threshold it selected. A threshold whose FPR is at least 0.98 or
whose recall is at most 0.005 is a failed detector and is never eligible, even
when its F1 is high on a PII-dense benchmark. A persistent gate or empty
replacement collapse never truncates the run; each one is appended to
`<output_dir>/quality_warnings.jsonl`. Training logs
`copy_loss`, `edit_loss`, `ctc_loss`, `gate_precision`, `gate_recall` and
`gate_fpr`, with no decoded prediction tables.

Evaluate a trained checkpoint with `evaluation.phase`. Both phases score
detection only -- whether the gate marks each annotated PII in full -- and
neither decodes a replacement:

```bash
# Fixed-threshold detection across the five transfer benchmarks (the default).
python -m src.edit_regen.evaluate preset=regen/text_profile_ctc \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth

# One task at a time, so a sweep can run one GPU per benchmark. The AI4Privacy
# tasks score under this phase too, but only when named.
python -m src.edit_regen.evaluate preset=regen/text_profile_ctc \
  'evaluation.tasks=[ai4privacy_pii_masking_300k_validation]' \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth

# Detection on the validation task, which is also where a threshold is chosen.
python -m src.edit_regen.evaluate preset=regen/text_profile_ctc \
  evaluation.phase=gate \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth

# Narrow the grid when only a few thresholds are wanted; 0.5 is always added.
python -m src.edit_regen.evaluate preset=regen/text_profile_ctc \
  evaluation.target_ckpt_path=outputs/regen/<run>/model.pth \
  'evaluation.thresholds=[0.25,0.35,0.65,0.75]'
```

`bash_scripts/eval/regen_detection.bash experiment_name=<run>` runs the
whole sweep, one task per allocated GPU. Every task records the full
copy-threshold grid (`evaluation.thresholds: null` →
`gate.DETECTION_THRESHOLDS`, 23 points sampled finer at the saturated ends):
the threshold is a comparison against gate probabilities the forward pass has
already produced, so the sweep is one broadcast axis and costs seconds per
benchmark, and no recall is reported without the curve that says whether it is
the model or the threshold. What stays restricted is *selection* — a threshold
is chosen on English validation alone, under `phase=gate`, and reaches the
frozen 10k holdout only as `evaluation.selection_json`. `evaluation.tasks`
defaults to the five transfer benchmarks and also accepts the three AI4Privacy
tasks (English validation, the frozen English 10k holdout, and the six-language
validation set); `phase=detection` selects on none of them. Every task writes
`<task>_<phase>_metrics.json` under `evaluation.output_dir`: per-threshold
precision, recall, F1, token FPR, per-type recall over the targeted PII and
per-type edit rates over the PII the editor copies, plus the checkpoint's path,
SHA-256 and metadata.

Read the sweep with `fpr` beside `f1`. The top of the grid is an all-edit
classifier — it covers every PII, and the containment rule charges it a false
positive only on documents annotating nothing — so on a PII-dense benchmark it
is the F1 maximum and a failed detector. `gate.eligible_thresholds` is the
bound both the in-loop checkpoint selector and the offline one apply.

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

The AI4Privacy benchmarks read the validation files only.

## The autoregressive profile baseline

`preset=profile_lm/smollm_135m` is the unconditioned counterpart of everything
else here: `HuggingFaceTB/SmolLM-135M`, fine-tuned from its published weights on
the 10.67M-profile pool with ordinary teacher forcing and causal attention. One
profile is one row, framed `[BOS] key:value; key:value ... [EOS]` in the pool's
own compact grammar, and every token is supervised. There is no LoRA or
`model/trainable` group: every parameter trains,
and `model.pth` save/resume works through the plain tensor-dump path.

**Each profile's key order is its own draw.** The permutation is taken at cache
build time from a stream keyed by `(key_order_seed, subset, source_index)`, so
the corpus holds ten million
distinct orderings instead of one and a value's field has to be read off its
key rather than off its position. `--key-order schema` builds the ablation, the
same corpus in schema order, into its own directory.

```bash
bash bash_scripts/cache/precompute_profile_lm.bash --workers 64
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
sbatch bash_scripts/slurm_run.bash bash_scripts/eval/profile_lm_generate.bash \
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
│   │   ├── regen/text_profile_ctc{,_multilingual,_multilingual_300k}.yaml
│   │   ├── regen/ablation/     # one change each on top of regen/ip_regen_lora
│   │   └── profile_lm/smollm_135m.yaml
│   ├── model/
│   │   ├── architecture/       # Python model + tokenizer implementation
│   │   ├── backbone/           # pinned pretrained checkpoint
│   │   ├── lora/               # frozen-decoder LoRA rank
│   │   └── trainable/          # which parts get gradients
│   ├── trainer/
│   │   ├── _common.yaml        # settings every recipe family shares
│   │   ├── regen/base.yaml
│   │   └── profile_lm/base.yaml
│   └── data/
│       ├── profile_lm/{ten_m,ten_m_smoke}.yaml
│       │                       # the bounded one names bounded tasks, not a cap
│       └── conditioned/{templates_en,templates_multilingual,templates_multilingual_300k,
│                        templates_multilingual_v6}.yaml
└── tasks/                      # low-level dataset task catalog
    ├── profile_lm.yaml         # the 10.67M-profile pool as plain autoregressive SmolLM rows
    ├── template_profiles.yaml  # 10M profiles rendered into OpenPII/Privasis templates
    ├── regen_eval.yaml         # Privasis-Zero, SPY, AI4Privacy benchmarks
    └── privasis.yaml           # membership-inference text corpora
```

The distinction between neighbours: a `model/backbone` config identifies a
pretrained checkpoint, `model/architecture` selects the Python implementation in
`src/edit_regen/models/` (`text_profile_conditioned_regen_qwen3` and its
unconditioned ablation `non_conditioned_regen_qwen3` are two architectures on
one backbone), a `data/` config selects training data and sampling policy, and
`tasks/` holds the paths and constructor settings for individually loadable
tasks. The pool cache is built by
`bash_scripts/cache/precompute_10m_profiles.bash`, the template cache by
`bash_scripts/cache/precompute_template_profiles.bash`, the profile-LM cache by
`bash_scripts/cache/precompute_profile_lm.bash`. Evaluation is a root command
because it can select across data groups.

## Adding a variant

A new option contains only its differences from the file it inherits:

```yaml
# @package data
defaults:
  - full
  - _self_

name: template_profile_en_tiny
eval_num_samples: 512
```

Same pattern for trainer recipes: a new schedule for ReGen belongs under
`run/trainer/regen/`; a recipe for another architecture gets its own family
directory, inheriting `/trainer/_common`. Add an entry to `tasks/` only when a
dataset constructor, path, split, or **size** is new.

Size is the one to watch, because a data group cannot set it: there is no
`data.num_samples`. How many rows a task reads is part of what that task is --
`template_profile_multilingual_300k_train` is a corpus, not a cap on one -- so
the count lives on the task entry in `tasks/`, and a group that wants a smaller
slice names a smaller task. That is why `ten_m_smoke` lists
`ten_m_profiles_ours_train_smoke` rather than capping `ten_m_profiles_ours_train`:
the 2,048 rows belong to the task, and no run can quietly retrain a named
corpus at another size.

`data.eval_num_samples` is the exception, and a different thing: it caps the
*held-out cohort* per eval task, which is a choice about how long validation
takes rather than about what corpus was trained on.

A new preset lists the groups it selects, `@package _global_`, with additions
before any `override` entries:

```yaml
# @package _global_
defaults:
  - /preset/regen/text_profile_ctc       # absolute, for a nested sibling
  - override /data/conditioned: templates_multilingual_300k
  - _self_

experiment_name: my_variant
```

## Run names and outputs

The default name is derived from the four selected components:

```text
text_profile_conditioned_regen__qwen3_0_6b__template_profile_en__base
```

It controls both the Hugging Face run name and the output directory; a preset
usually sets a literal `experiment_name` instead. Each completed training run
writes `saved_config.json`, `resolved_config.yaml`, and the canonical checkpoint
`model.pth` there.

`evaluate.yaml` is the one root config every evaluator composes. It has no
default preset and derives `evaluation.target_ckpt_path` from
`${trainer.output_dir}`, so evaluating a run means composing it with the same
`preset=` (and the same `experiment_name=` if a script injected one). ReGen
options live directly under `evaluation`; the profile LM's sampling options
under `evaluation.profile_lm`.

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

## Couplings the config cannot enforce

These are checked in Python, after the model starts loading, and are the ones
worth knowing before launching a long job:

- A template cache is built to one `upsample_factor`; a model with fewer CTC
  frames per source token than the cache's widest edit needs is refused at
  startup (`CachedNaturalProfileDataset.validate_upsample_factor`).
- A ReGen that trains `full_decoder` injects no LoRA and needs no `model/lora`
  group; every other trainability selection injects adapters and needs one.
- `full_decoder` never folds a trained checkpoint's explicit adapters into the
  base: a `pretrained_ckpt_path` with `decoder_state: explicit_lora` is refused
  under `model/trainable=full_decoder_heads`.

## Other commands

```bash
# The 10.67M profile pool every recipe draws its profiles from.
bash bash_scripts/cache/precompute_10m_profiles.bash --workers 64
```

For what the models, datasets, and evaluators actually do at runtime — cache
schemas, metric names, reporting cadences, AI4Privacy task semantics — see
[`docs/training_behaviour.md`](../docs/training_behaviour.md).
