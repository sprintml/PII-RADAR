---
license: apache-2.0
library_name: transformers
pipeline_tag: other
language:
  - en
tags:
  - pii
  - anonymization
  - text-editing
  - privacy
base_model:
  - Qwen/Qwen3-0.6B
  - answerdotai/ModernBERT-base
---

# ReGen

ReGen rewrites the personally identifiable information (PII) in a document so that it describes a
*different* person, and copies every other token verbatim. The target identity is either a profile
you supply as text or a profile sampled from a learned prior. The model is released for inference
only.

A sibling release, [ReGen-Text](https://huggingface.co/SprintML/ReGen-Text), reads the target
profile as plain text in front of the document instead of through the encoder and prior described
here; both share this repository's `modeling_regen.py`.

## Weights

This repository holds the modeling code, the configuration and the two tokenizers. The weights are
**not** on the Hub: point `from_pretrained` at a local export directory, which carries the same
`config.json`, `modeling_regen.py` and `profile_tokenizer/` as this repo plus `model.safetensors`.
That directory is produced by `src.edit_regen.hub.export` from three checkpoints -- the ReGen
editor, the profile VAE its encoder and posterior come from, and the DDIM prior.

```python
from transformers import AutoModel

# a local export directory, not the Hub id: this repo carries no weights
model = AutoModel.from_pretrained("/path/to/ReGen", trust_remote_code=True).to("cuda").eval()

docs = ["Contact Ann Lee at ann.lee@example.org or +1 415 555 0134."]

# 1) Condition on given profiles (one per document).
profile = model.format_profile({"given_name": "Mark", "last_name": "Twain",
                                "email": "mark.twain@example.com", "phone_number": "+1 212 555 0199"})
out = model.regenerate(docs, profiles=[profile], copy_thr=0.5)

# 2) Sample the target profile from the DDIM prior instead.
out = model.regenerate(docs, sample_profiles=True, copy_thr=0.5)

out.texts          # regenerated documents
out.input_ids      # [B, T]   tokenized inputs (right-padded, EOS included)
out.output_ids     # [B, T']  regenerated token ids (right-padded)
out.copy_mask      # [B, T]   True where the source token was copied
out.edits          # per document: list of (original_span_ids, replacement_ids)
```

`AutoTokenizer.from_pretrained` against this repo id still works for the tokenizers alone.

Both `input_ids` and `output_ids` come with an attention mask (`attention_mask`,
`output_attention_mask`). `copy_mask` is `False` at edited and padded positions; `copy_probabilities`
holds the gate's P(copy) per source token. An edit whose replacement is empty is a deletion.

`regenerate` raises a `ValueError` when `profiles` does not have exactly one entry per document, when
`profiles` is passed together with `sample_profiles=True`, or when neither is given. `batch_size`
chunks long inputs; a `torch.Generator` makes sampled profiles (and `sample_posterior=True`)
reproducible.

Lower-level entry points: `encode_profiles(ids, mask)` and `sample_profiles(n, ...)` return the
`[B, 4, 768]` conditioning latents, and `forward(input_ids, attention_mask, profile_latents,
copy_thr)` runs regeneration on pre-tokenized documents.

## Profiles

Profiles are serialized as `key:value; key:value` over these 21 fields, in this order:

```
region, sex, given_name, last_name, email, date_of_birth, age, city, state, postcode, country,
address, national_id, tax_id, passport, driver_license, credit_card_number, card_expiry, cvv,
phone_number, ip_address
```

`model.format_profile(mapping)` renders a dict this way and skips empty fields. Any subset of fields
is valid.

## Architecture

| Component | Details |
|---|---|
| Profile encoder | ModernBERT-base (fine-tuned), four windowed mean-pooled slots, FP32 |
| Posterior | Diagonal Gaussian over the slots; the mean (`h + MLP(h)`) is the latent used at inference |
| Projector | `alpha · RMSNorm(W2 · SiLU(W1 z))` into the Qwen3 embedding space, FP32 |
| Decoder | Qwen3-0.6B run **bidirectionally** with rank-64 LoRA on q/k/v/o, bf16 |
| Copy gate | `Linear(1024, 1)` on every document position; edit iff `sigmoid(logit) < copy_thr` |
| Replacement | One pass: `frame_expand` turns each token state of a detected span into `upsample_factor = 2` CTC frames, the tied Qwen3 output head scores those frames, and they are greedily CTC-decoded (collapse repeats, then drop PAD blanks) |
| Profile prior | Layout-conditioned FiLM MLP DDIM over the posterior means (v-prediction, cosine schedule, 50 deterministic steps of 1000) |

The four projected slots are prepended to the document embeddings as a soft prefix. The decoder
reads one position per source token: a CTC frame is a transform of a token's own state, not a
sequence position, so nothing is carried through attention merely to be decoded from. Copied
source tokens are preserved exactly; only the tokens inside edited spans change. A span may change
length, up to `upsample_factor` (2) tokens per source token — a longer replacement cannot be
expressed.

### Sampled profiles

The DDIM is conditioned on a layout vector: the number of Qwen3 value tokens of each of the 21
fields plus the total profile length. Without a source profile these are drawn from a factorized
categorical prior fitted on the training pool (one categorical per field, plus one for the
non-value overhead given the number of present fields). Field co-occurrence is therefore not
modeled. You may pass explicit `layout_counts` (`[n, 21]`) and `total_lengths` (`[n]`) to
`sample_profiles` or `regenerate` instead.

The encoder, posterior and DDIM in this revision all come from one profile VAE, which is also the
VAE the editor's projector and LoRAs were warm-started from, so both conditioning modes share one
latent space (`vae_lineage_matched: true` in `config.json`, next to the checkpoint hashes).

## Training data

The editor was trained for one epoch on 1 156 425 documents built from OpenPII and Privasis-Zero
placeholder templates, read as if every document were about one person. Each template is rendered
twice from two independently drawn profiles of a 10.67M-profile synthetic pool (plus generated
anglophone profiles for the English benchmarks' postcodes and state codes): the source profile fills
the input, the target profile the label, so source and target spans differ in token length.
Placeholder types outside the 21 fields keep their template value in both renderings and so
supervise copying. Documents needing more than two CTC frames per source token to state their
replacement were dropped when the corpus was built.

The encoder, posterior and projector come from a profile reconstruction VAE trained on the same
pool; the LoRAs, `frame_expand` and the copy gate were warm-started on 10M profile pairs and then
trained for editing.

## Evaluation

Both tables are this run's own end-of-epoch validation of exactly these weights, not a separate
benchmark run; the sample counts are small.

Gate decisions on the AI4Privacy `pii-masking-300k` English validation split (512 documents, scored
in source-token coordinates, conditioned on a pool profile that states the record's annotated fields):

| copy_thr | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|
| 0.25 | 0.901 | 0.663 | 0.764 | 0.025 |
| 0.35 | 0.885 | 0.687 | 0.774 | 0.031 |
| 0.50 | 0.862 | 0.716 | 0.782 | 0.040 |
| 0.65 | 0.833 | 0.743 | 0.785 | 0.052 |
| 0.75 | 0.804 | 0.762 | 0.782 | 0.064 |

Replacement quality **given gold spans**, over the 194 spans of 32 held-out template documents:
32.5 % of spans are reproduced exactly, token error rate 0.50 against the target values, no empty
replacements, output/target length ratio 0.86. This isolates the CTC head from the gate; end-to-end
regeneration additionally depends on the spans the gate finds.

These gate numbers are conditioned on a profile and do not measure unconditioned PII detection.
AI4Privacy annotates types (e.g. `TIME`, `TITLE`, `PASS`, `USERNAME`) that the 21-field pool does
not cover; those count as copy targets.

## Notes

- The decoder is bidirectional; this is not a causal language model and has no `generate()`.
- Documents are tokenized with the Qwen3 tokenizer (`add_special_tokens=False`, EOS appended) and
  padded on the left internally; profiles use the ModernBERT tokenizer (`profile_tokenizer/`).
  Both are attached to the loaded model as `model.tokenizer` and `model.profile_tokenizer`; to load
  them separately, pass `trust_remote_code=True` to `AutoTokenizer.from_pretrained` as well.
- Loading with the default `dtype="auto"` reproduces the training numerics: bf16 decoder, FP32
  encoder/posterior/projector/DDIM.
- Requires `transformers>=5` and `torch`.
