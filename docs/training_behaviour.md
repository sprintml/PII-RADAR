# Training behaviour

How the trained models, datasets, and evaluators behave at runtime. For the
config layout and the exact override paths, see
[`config/README.md`](../config/README.md).

## Dataset preprocessing and evaluation

ReGen trains on `data/conditioned=natural_500k`: independently sampled 10M
profiles rendered into filtered DCLM documents, with detection labels in source
coordinates and variable-length replacement targets stored separately (see
[Variable-length replacement](#variable-length-replacement)).
`data/conditioned=templates_en` adds the OpenPII and Privasis-Zero placeholder
templates filled the same way (`src/edit_regen/data/templates/`): a placeholder
of a mapped type is a profile edit whichever persona the corpus attributed it
to, every other placeholder keeps its template value and is copied, and
documents are rendered whole, so a row can run to thousands of tokens.
`templates_multilingual` is the same corpus over all 30 OpenPII languages.
Evaluation runs on the catalog tasks in `config/tasks/regen_eval.yaml`.

ReGen evaluation keeps the aggregate copy/edit confusion matrix and also writes
`metrics.pii_type_metrics`, keyed by the dataset's original PII annotation
names. Each type reports edit-token TP, FN, TPR, and FNR; profile-conditioned
runs additionally report replacement-token accuracy per type. Copy-token rates
remain aggregate because non-PII tokens do not have a PII type.

The AI4Privacy evaluation tasks use the pinned Hugging Face validation files.
`ai4privacy_pii_masking_300k_english_validation` evaluates the English file;
`ai4privacy_pii_masking_300k_validation` evaluates all six languages. They
derive token-aligned PII positions from each row's exact `privacy_mask`
character offsets, preserve the dataset's label names in per-type metrics, and
skip only masks they cannot read. A record whose mask is empty, or annotates
only types the profile schema has no field for, is a document the editor must
copy unchanged and is evaluated as one -- roughly 21% of the English files --
because the false-positive and off-target rates are undefined without it. For a
profile-conditioned model, the drawn 10M profile is prepended to the document as
the text prefix. Because the dataset does not
provide token-aligned alternative profiles, replacement accuracy on these tasks
is same-value reconstruction; TPR/TNR are the intended metrics.

`ai4privacy_english_10k_holdout` evaluates 10,000 English records carrying PII
the editor rewrites, plus the 2,663 documents with nothing to rewrite that fall
in the same prefix of the pinned training file: 12,663 records. It uses the
training file because the English validation file contains fewer than 10,000
records, and it pins its membership as a list of source record ids in
`config/benchmarks/` rather than as whatever a `num_samples` cap happens to
collect. It replaces `ai4privacy_pii_masking_300k_english_10k`, which held the
same 10,000 targeted records and none of the rest.

The SPY evaluation tasks, `spy_legal_questions` (4,197 records) and
`spy_medical_consultations` (4,491), read the pinned placeholder JSONL files of
`mks-logic/SPY` and render each record's `<TYPE>` placeholders with Faker at load
time, over seven PII types: `ADDRESS`, `EMAIL`, `ID_NUM`, `NAME`, `PHONE_NUM`,
`URL`, `USERNAME`. Because values are inserted at annotated positions the spans
are exact by construction, and one value per type per record means a record's
values form a coherent profile.

Three consequences worth knowing:

- `faker_seed` is part of the task identity alongside `revision`, and so is the
  installed Faker version; both are recorded in the result metadata. Upstream's
  own `SPY.py` shuffles with the unseeded global `random` module and is therefore
  not reproducible; this loader draws each record's values from an RNG keyed by
  `(faker_seed, subset, source_index)`, which is invariant to read order and
  `num_samples`.
- Its published loading script cannot be used at all: `datasets` 5 removed
  script-based loading. The JSONL files are read directly. Its
  `trailing_whitespaces` column is also unusable — it disagrees with `tokens` in
  about 98% of rows — but tokens carry their own trailing whitespace, so the text
  is reconstructed by concatenation.
- SPY's prose also contains PII-looking strings that upstream left un-annotated,
  so its copy specificity (TNR) is a lower bound.

Like Privasis and AI4Privacy, SPY supplies detection spans rather than
token-aligned alternative profiles, so replacement accuracy on it is same-value
reconstruction; TPR/TNR and per-type recall are the intended metrics.

### Shared machinery and evaluation artifacts

All three external corpora share
`src/edit_regen/data/external_pii.py::ExternalPIIEvalDataset`, which owns
decoder tokenization with offsets, character-span-to-token alignment, copy/edit
label construction and profile encoding. A dataset supplies only `add_samples`
and `_resolve_record`. Note that `evaluate_configured_regen` reads
`conditioning_profile_fields` and `conditioning_profile_serialization` with a
*defaulting* `getattr`, so hoisting either into the base class would silently
change the Privasis metrics JSON; `tests/test_external_pii_dataset.py` pins that.

Every ReGen evaluation also writes an artifact directory under
`evaluation.artifact_dir` (default `${evaluation.output_dir}/artifacts`): one
Arrow row of counters per evaluated record, a provenance manifest including the
checkpoint SHA-256, the report's CSV tables, and `REPORT_INSTRUCTIONS.md`.
Reports are written from those files rather than from Slurm logs. The artifacts
hold no story text, profile text or token ids. The per-record totals are
reconciled against the metric containers before any shard is promoted, so a
drifting reduction fails loudly instead of producing a wrong artifact. Tables can
be re-derived on CPU with
`python -m src.edit_regen.evaluation.regen metrics --run-dir <dir>`, and rolled
up across tasks with `... regen report --root <artifact-root>`.

The artifacts add two counters the metrics JSON cannot express:
`replacement_correct_on_predicted_edit` and, from it,
`attempted_replacement_accuracy` — accuracy among positions where the gate
actually chose edit — plus `copied_contribution`, the share of the reported
replacement accuracy that comes purely from false-negative copies. On a
same-value task those are the only defensible replacement figures.

## Attention backend

The ReGen Qwen architecture selects `attn_implementation: sdpa`. PyTorch's
scaled dot-product attention dispatcher automatically chooses a compatible
fused CUDA implementation where the device, dtype, shape, and attention mask
permit it. The implementation falls back safely when a fused kernel cannot
represent a particular mask.

## Batch size

`global_train_batch_size` is the effective batch across ranks and accumulation.
Python derives `gradient_accumulation_steps` from `WORLD_SIZE` and rejects
non-divisible combinations, so changing cluster size cannot silently change the
intended batch.

## Text-conditioned ReGen

`regen/text_profile_ctc` is the ReGen recipe:

```bash
bash bash_scripts/regen/precompute_template_profiles.bash --workers 64
bash bash_scripts/train.bash preset=regen/text_profile_ctc
```

`model/architecture=text_profile_conditioned_regen_qwen3_upsample10` builds
`TextProfileConditionedQwen3RegenLM`: the ReGen heads with the target profile
rendered as the 10M pool renders it, tokenized by the decoder's own
tokenizer and placed before the document in the same row, closed by EOS. The
decoder reads the whole row; the gate, its losses, the counts and `generate`
read only the positions after the row's first EOS (`document_mask`), so the
profile is context and never a target and `generate` returns the document
alone. Its checkpoint is a `text_profile_conditioned_regen` checkpoint that
restores only into itself.

It trains on `data/conditioned=templates_en`, whose rows carry the prefix in
`input_ids` and `-100` labels over it; `edit_spans` and `pii_positions` stay in
document coordinates, and the data bundle refuses that cache under any other
ReGen. The cache is built at ten CTC frames per source token. `upsample_factor`
sets how many frames a span's replacement decodes from, so it bounds how much
longer a target value may be than the source value it replaces, and the builder
drops any document that exceeds it (`skipped.replacement_too_long`).
`frame_expand` (`hidden x upsample_factor*hidden`) is the one weight whose
shape follows the factor, so checkpoints do not cross factors.

`preset=regen/text_profile_ctc_multilingual` is the same recipe on every
language the template shards carry rather than English alone
(`data/conditioned=templates_multilingual`, built with `--language all`).
Privasis contributes the same English documents; OpenPII contributes all 30 of
its languages instead of the 163,740 English rows out of 1.31M, which roughly
doubles the corpus to about 2.5M documents and puts non-Latin scripts and
non-English name, address and date conventions in front of the gate. Nothing
else about the render changes except what reads the row's language -- the birth
cue and the date-format inventory -- and the profiles are still drawn uniformly
over the pool, so a German or Japanese document is as likely to be rewritten to
a US identity as an English one is. That is what the preset trains the gate to
accept, not a modelling claim about who those documents are about.

Every document is read as one person's: a mapped placeholder is an edit
whichever persona the corpus attributed it to, so the people a template tells
apart share the source profile in the input and the target profile in the
target. What stays is what the 10M schema has no field for, and that is copy
supervision.

Three things about a document are drawn rather than copied, all per document
and all applied to both sides of a pair so a replacement fits the span it is
decoded from: an address layout per annotated address, whether the state is
written as its official code (`NSW`, `BY`) or in full, and a birth-date layout
out of six numeric ones and the ten its language writes. The profile is never
reshaped for any of them -- it states the whole address and the pool's own date
-- so the supervision is "write this value the way this document writes values".

`non_conditioned_regen_qwen3` is the ablation with no profile at all: the same
heads and objective over the document alone, so a run measures what detection
and replacement owe to the conditioning.

`model.trainable.components` selects any of `loras`, `full_decoder`,
`copy_gate`, and `frame_expand`; the default is `[loras, copy_gate,
frame_expand]` (`model/trainable=loras_heads`). The two decoder treatments are
mutually exclusive, since each claims the same weights:

- `loras` (`model/lora=rank64` and friends) injects and trains rank-limited
  adapters on the attention projections of the frozen decoder.
- `full_decoder` (`model/trainable=full_decoder_heads`) trains the dense LM
  itself; no adapters are injected and the run names no LoRA group. Its
  checkpoint (`decoder_state: merged_full`) carries the whole decoder. A
  `pretrained_ckpt_path` that still holds explicit adapters is refused under
  this treatment rather than silently restored.

The conditioned evaluator runs on the benchmark tasks in
`config/tasks/regen_eval.yaml` and reports the normal copy/edit rates together
with replacement-token accuracy, reconstructed-story token accuracy, story
exact match, and per-PII-type gate and replacement accuracy.

## Variable-length replacement

`preset=regen/text_profile_ctc` supervises replacements that have their own token length
in one pass. The cached row carries detection labels in source coordinates and
the true replacement separately, in `edit_spans`; the collator passes that
ragged list through as a model input rather than folding it into the labels.

`Qwen3RegenLM.forward_backbone` reads the row once, at one position per
source token. The copy
gate scores each token's state directly, so `copy_logits` stay in source
coordinates. A replacement may be longer than the span it replaces, so CTC
needs more frames than the span has tokens -- but a frame need not be a
sequence position. `frame_expand`, one `hidden x upsample_factor * hidden`
matrix, turns each token state into `upsample_factor` consecutive frames
(`expand_frames`), and each edit span's replacement is scored with
`F.ctc_loss` in float32, PAD as the blank, over its
`upsample_factor * span_length` frames.

**Why the frames are not positions.** The objective used to interleave
`upsample_factor - 1` PAD slots into the sequence and decode from those. On
this corpus only **6.5%** of source tokens fall inside an edit span (8.0 spans
per document, 7.6 tokens each), and nothing reads a slot outside one: the gate
reads token states, the loss and the decoder gather span positions. So 93.5%
of the slots were computed by all 28 layers and then discarded, at a doubled
sequence and quadrupled attention. Nothing was bought with them. Attention
here is bidirectional (`config.is_causal = False`), so a slot after token `i`
attends over exactly the key/value set token `i` does; its input embedding is
a constant PAD and its only other input is its position, which is what a
per-frame transform of the token's own state encodes. And CTC's likelihood
already factorizes over frames given the backbone, so the loss never exploited
whatever the slots might have learned from each other.

Measured on an A40 with `.cache/ctc_bench/bench_expansion.py`, which times both
shapes against the same weights and the same spans -- bf16 autocast, gradient
checkpointing, `upsample_factor` 2:

| batch | tokens | spans | upsampled ms / GiB | expanded ms / GiB | speedup | memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p50 x 4 | 856 | 39 | 904 / 3.4 | 484 / 3.2 | 1.87x | 1.06x |
| p50 x 8 | 856 | 65 | 1727 / 4.8 | 899 / 4.1 | 1.92x | 1.17x |
| p50 x 16 | 856 | 133 | 3363 / 7.8 | 1738 / 6.1 | 1.93x | 1.28x |
| p99 x 4 | 2780 | 76 | 3454 / 5.2 | 1506 / 3.8 | 2.29x | 1.37x |
| p99 x 8 | 2780 | 113 | 6882 / 8.5 | 2941 / 5.8 | 2.34x | 1.48x |
| p99 x 16 | 2780 | 188 | 13846 / 15.5 | 5808 / 10.0 | 2.38x | 1.56x |

The gain grows with length because attention is the part that scales
quadratically: per-row cost is roughly `L * (1 + L/6144)` for Qwen3-0.6B,
where the attention term matches the linear one at L = 6144. It falls short of
that ratio because the CTC loss itself does not shrink -- the same spans, the
same frames, the same vocabulary projection, now over 6.5% of half as many
positions. The expansion costs `upsample_factor` times one `d x d` matmul on
those positions.

It also makes the factor cheap. Raising `upsample_factor` from 2 to 4 used to
quadruple the sequence; now it widens one matmul on those 6.5% of positions,
so the 2-frames-per-token cache rule -- which drops 8.6% of template rows and
2% of DCLM rows -- can be relaxed by rebuilding at a larger factor.

`frame_expand` is initialized to `upsample_factor` stacked identities plus a
perturbation of 0.02/sqrt(d), so an untrained model reads each token's state
once per frame; it is a trained head and must be listed in
`model.trainable.components` (`model/trainable=loras_heads`), or every frame
of a token would keep the same logits and a replacement could never exceed one
token per source token.

A batch's spans are scored in one call (`span_ctc_loss`). Their states are
gathered into a single tensor, so the vocabulary projection and the dynamic
program each run once per step instead of once per entity, and the log
probabilities are reduced to the classes the batch's targets name, the blank,
and one trailing class carrying the rest of the vocabulary's mass. That last
class is what keeps the reduction exact: the recursion never reads it, but it
leaves each row a distribution, so both the loss and its gradient match
full-vocabulary CTC while the float32 tensor stays `[frames, alphabet]`. Span
bounds are resolved against a host copy of the attention mask, which costs one
device synchronization per batch rather than two per span. The per-span losses
are summed and divided by the target token count. A row with no editable span
contributes a graph-connected zero, and that zero is routed through
`frame_expand` as well -- nothing else reaches it without a span, and DDP wants
a gradient for every trained parameter on every rank.

The expansion and the projection are chunked together and **each chunk is
checkpointed on its own**, which bounds the transient `[chunk, 152k]` float32
tensor by `chunk_positions` *frames* -- the chunk stride is
`chunk_positions // upsample_factor` source states -- instead of by how many
the batch holds. Checkpointing
the whole loss instead is the same arithmetic but keeps one such tensor per
chunk alive across the recompute, so the transient grows with span count and
therefore with document length: measured in isolation on an L40, 0.73 GiB at
486 slots, 1.89 GiB at 1,466 and 4.81 GiB at 3,974, against a flat 0.58-0.62
GiB per chunk. That matters because the length-grouped sampler puts the longest
rows in a batch together, so the spike lands exactly on the batches that are
already the largest, and the loss is also 1.6x slower there (282 ms against 178
ms for 3,974 slots, both against 1,672 ms for a per-span loop). Whole-step
shares on an L40, four documents per batch: 5.4% at 856 tokens and 39 spans,
1.7% at 2,780 tokens and 76 spans; a per-span loop costs 15.6% at p50. The three losses, copy, edit and CTC, are combined by
`ReGenTrainer.compute_loss` with `trainer.lambda_{copy,edit,token}`.

Capacity is a property of the cache, not a filter at training time. The
builders (`src/edit_regen/data/templates.py`, the DCLM
`experiments/profile_conditioned_500k/build_data_v4.py`) reject a document
whose replacement in any field needs more than the factor they were built at
(`required_upsample_factor`, the ceiling of the CTC-required length over the
span length) and record `upsample_factor` and `max_required_upsample_factor`
in the manifest; the reader refuses a model whose factor is smaller. A
document longer than Qwen3's 40,960 positions is dropped at build time as well
(`max_document_tokens`; this used to be a cap on the doubled length, so caches
built before the frames moved off the sequence are merely conservative). The
length-grouped sampler bins on the source length, which is now the sequence
length outright.

That sampler is `PrecomputedLengthGroupedSampler`, and it groups by length at
the granularity of a *step across every rank* rather than a megabatch, which
`transformers` does not. The difference is not cosmetic. Upstream permutes,
cuts into megabatches, and sorts each one descending; Accelerate's
`BatchSamplerShard` then hands batch `i` to rank `i % world_size`. Every
megabatch therefore puts its longest documents at the same offset, and rank
zero draws them for the whole run — a fixed straggler, not a stochastic one.
On the template cache (1.23M rows, median 856 tokens, max 14,959), costing a
microbatch as its padded positions plus an attention term over twice them,
rank zero does **1.91x** the mean rank's work and **48%** of the world's GPU
time is spent in the collective. The live signature is one device near capacity
at full power beside peers holding a third of the memory at idle clocks, all
reporting 100% utilization — that number is the NCCL spin, not work.

`length_balanced_indices` sorts globally instead and cuts at
`world_size * per_device`, so every rank in a step draws one length band:
**1.0015x** and 0.15% idle on the same corpus, every rank within 0.03% of the
mean, worst single step 1.12x. Nothing is dropped or truncated. Three details
carry it. Ties break on a fresh permutation, so equal-length documents still
batch together at random — 98.8% of that corpus sits in a tie group wider than
a step, so batch composition stays about as mixed as a megabatch made it. A
step keeps its internal sort, since padding to the longest row is the point of
grouping, and the resulting lead microbatch is rolled along the ranks from step
to step; without that roll rank zero keeps a 3% edge. Whole steps are then
shuffled so length does not order the run, except that the longest step is
pinned first — a world that cannot fit it should fail at once rather than an
hour in — and the remainder too short to fill a step stays last, because a
short run in the middle would shift every later batch onto a different rank.

At inference `generate` runs the same pass, detects spans with the gate,
CTC-decodes each span's expanded frames (argmax, collapse repeats, then remove blanks) and
splices the results back into source-token coordinates, preserving every
copied source ID exactly. Decoding is planned on the host and then projected
in one chunked pass over every detected span's slots, for the same reason the
loss is batched. Gate labels stay in source coordinates and never
enter the model.

## The autoregressive profile LM

`preset=profile_lm/smollm_135m` trains `HuggingFaceTB/SmolLM-135M` from its
published weights on the 10.67M-profile pool with plain teacher forcing. It is
the only model here with no conditioning at all, which is the point: it
measures what a causal LM learns about the profile distribution itself.

### The cache

`src/edit_regen/data/profiles/lm.py` builds it from the same source parquet and
the same seeded split as the paired pool cache (`split_seed: 123`, 50k held out
per subset), so a profile held out there is held out here. The rows are its
own, under algorithm `10m-profiles-smollm-shuffled-keys-v1`:

| column | meaning |
| --- | --- |
| `input_ids` | `[BOS]`, the rendered profile, `[EOS]` -- in SmolLM both are `<\|endoftext\|>` (id 0) |
| `profile_token_roles` / `profile_field_ids` | key/value/other and the **canonical** schema index, as in the pool cache |
| `field_order` | the permutation this row drew, all 21 canonical indices whether or not the row states the field |
| `length` | what `group_by_length` reads |

Measured over the built cache, framing included: 245.7 SmolLM tokens per
profile for `profiles` (1,759,762,014 tokens over 7,161,502 rows) and 217.2 for
`mockaroo_profiles` (762,736,285 over 3,512,327), so the 10,573,829 training
rows are 2.50B tokens -- 18.6 per parameter against a Chinchilla-optimal 20,
which is why the recipe is one epoch.

Two things the builder must do that the paired builder does not, both because
the rendered key order is a permutation rather than the schema's own:

- the grammar is passed explicitly. `grammar_for_keys` looks a schema up by
  *exact* key tuple, so a permutation matches nothing and would silently fall
  back to `plain-key-value-v1` (`": "`), rendering the whole corpus in a
  grammar the pool never used;
- `render_profile` numbers fields by their position in the key order it is
  given, so those ids are remapped back to canonical schema indices before they
  are stored. Per-field reporting and the memorization index both key on the
  schema, not on where a field happened to land.

The manifest records `key_order`, `key_order_seed` and a prose
`key_order_policy`, so a schema-order cache (`--key-order schema`, the
ablation) can never load as a shuffled one.

### What the validity flags mean here

`ParsedProfile.schema_valid` and everything above it — `parse_valid`,
`complete_schema`, `strict_generation_valid` — all AND in `ordered_keys`, the
canonical schema order. A corpus with a per-profile permutation is
`ordered_keys: False` by construction, so a perfect model would score zero on
every one of them. `generation.py` therefore also publishes
`unordered_schema_valid`, `unordered_parse_valid`, `unordered_complete_schema`
and `unordered_strict_generation_valid` (plus
`reference_unordered_strict_generation_valid`), which are the same conjunctions
with the ordering dropped, and `GENERATION_METRICS_VERSION` is 6. No existing
flag changed value; `ReferenceCalibration.update` now gates on the order-free
flag, because everything it accumulates is keyed by field.

### Reporting

Held-out cross entropy comes from the ordinary Hugging Face evaluation loop on
`trainer.eval_steps`, which this objective — unlike the ReGen recipes' — can be
scored by. The sampling validation is separate: every
`trainer.generation_eval_steps` steps rank zero draws
`trainer.generation_eval_samples` profiles from the `[BOS]` prompt, parses each
at its first EOS, and updates `GenerationMetrics`, a `CollisionIndex` and the
mined-template `field_format_summary`. A sample is offered to the collision
index only when it round trips exactly — re-rendering its parse reproduces its
own token ids — so a memorization hit is never over a value the model did not
write; the skipped count is reported as `eval/collision_evaluated`.

The reference cohort is built once from `trainer.generation_reference_samples`
validation rows, with their cached tokens, and is scored by the same checkers.
Aggregates land in `eval/` (`unordered_strict_valid`, `ordered_keys`,
`strict_valid`, `unordered_complete_schema`, `exact_collision_rate`,
`near_collision_rate`, `profile_uniqueness_rate`, the format rates and their
`_reference` counterparts); each per-field family is its own W&B section,
`eval_field_presence/<field>`, `eval_field_unique/<field>`,
`eval_field_entropy/<field>`, `eval_field_distance/<field>`,
`eval_field_format/<field>` and `eval_field_format_reference/<field>`. Every
validation also appends a line to `<output_dir>/validation.jsonl`, and the
sampler saves and restores the global RNG state so an in-loop validation never
reseeds the run it is validating.

`ProfileLMTrainer` writes `profile_lm_objective.json` next to the final
`model.pth`, recording the schema, grammar, key-order policy and tokenizer
fingerprint the checkpoint was trained under.

### Padding is not EOS

SmolLM declares one token, `<|endoftext|>` (id 0), as bos, eos, unk *and* pad.
`DataCollatorForLanguageModeling` masks labels by value
(`labels[labels == pad_token_id] = -100`), so padding with it sets every row's
real EOS label to `-100` and the model is never trained to stop: it writes one
profile and runs straight into the next. The profile LM therefore pads with
`<|im_end|>`, a reserved token the grammar cannot produce, and refuses to build
or train if the pad id equals the EOS id or if a rendered row contains it.

The first full run was trained before this was caught, which is what it looks
like from the metrics: `eos_valid` and `unique_keys` at 0, `syntax_valid` 0.27
and `allowed_keys` 0.41 (the cohort is one profile plus the start of a second,
cut at `generation_max_new_tokens`), while per-field diversity and the mined
format rates were healthy -- 0.807 against a 0.840 reference ceiling. Held-out
loss is unaffected, since the masked position simply contributed nothing.

### The generation corpus

`evaluation.profile_lm.samples_path` writes one Arrow IPC shard per rank under
`PROFILE_LM_GENERATION_SCHEMA`: `evaluation_index` (the row's place in the
unsharded cohort), the generated `text`, the parsed `keys`/`values`,
`field_count`/`token_count`, the EOS flags, each validity flag including the
`unordered_*` ones, and the per-row memorization verdict
(`collision_evaluated`, `exact_full_profile`, `near_collision`,
`maximum_exact_field_overlap`, the last `-1` where the sample was not offered
to the index). A shard is staged as `*.partial` and promoted only on a clean
close, so a killed job leaves nothing a reader would mistake for a complete
corpus.

The shards' metrics documents reduce with
`python -m src.edit_regen.evaluation.profile_lm merge --shards '<glob>'`. The
reference calibration is taken from one shard rather than summed -- every shard
calibrated against the whole held-out cohort, so summing would count it once
per shard -- and only the generation counters merge, under the identity check
`GenerationMetrics.merge_states` already enforces. The corpora need no merge:
pyarrow reads the shard files as one dataset.

## Standalone Hub model

`src/edit_regen/hub/modeling_regen.py` re-implements inference without importing this package.
**ReGen-Text** (`ReGenTextModel`): the profile is tokenized by the decoder's tokenizer, closed by
EOS and placed before the document in one row; the dense decoder reads the row, `document_mask` cuts
at the row's first EOS exactly as `TextProfileConditionedQwen3RegenLM` does, and the gate and the
CTC decode of each detected span's expanded frames see only the document, with `copy_thr` (default
0.5, edit iff P(copy) < threshold). Instead of a profile string it can sample a row of the 10M pool
cache (`config.profile_pool_path`, an absolute path on the exporting host, `profile_pool_subsets` ×
`profile_pool_splits`, memory-mapped through `pyarrow` on first use, optionally rejection-sampled
for `required_fields`): the cached `input_ids` are the trained prefix verbatim. Outputs are
right-padded `input_ids`/`output_ids` in document coordinates, a copy mask (True = copied),
per-document `(original_span, replacement)` edits, and `profile_ids`/`profile_texts`. The exporter
(`src.edit_regen.hub.export`) writes the card from `src/edit_regen/hub/cards/` and verifies
token-exact parity with `TextProfileConditionedQwen3RegenLM.generate` plus a pool-draw check before
publishing.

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
  trainer.gradient_checkpointing=true
```
