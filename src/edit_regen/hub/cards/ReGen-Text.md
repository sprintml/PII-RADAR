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
---

# ReGen-Text

ReGen-Text rewrites the personally identifiable information (PII) in a document so that it describes
a *different* person, and copies every other token verbatim. The target identity is a profile written
as plain text in front of the document: either one you supply, or one sampled from the 10.67M-profile
pool the model was trained on. The model is released for inference only.

It is the text-conditioned sibling of [ReGen](https://huggingface.co/SprintML/ReGen), which encodes
the profile with ModernBERT and can sample identities from a learned DDIM prior. Both share this
repository's `modeling_regen.py`; this one has no encoder, projector or prior -- the profile is
ordinary context for the decoder.

## Weights

This repository holds the modeling code, the configuration and the tokenizer. The weights are **not**
on the Hub: point `from_pretrained` at a local export directory, which carries the same `config.json`
and `modeling_regen.py` as this repo plus `model.safetensors`. That directory is produced by
`src.edit_regen.hub.export` from the text-conditioned ReGen checkpoint.

```python
from transformers import AutoModel

# a local export directory, not the Hub id: this repo carries no weights
model = AutoModel.from_pretrained("/path/to/ReGen-Text", trust_remote_code=True).to("cuda").eval()

docs = ["Contact Ann Lee at ann.lee@example.org or +1 415 555 0134."]

# 1) Condition on given profiles (one per document): a string or a field mapping.
out = model.regenerate(docs, profiles=["given_name:Mark; last_name:Twain; email:mark.twain@example.com"])
out = model.regenerate(docs, profiles=[{"given_name": "Mark", "last_name": "Twain"}])

# 2) Sample the target profile from the training pool instead, optionally requiring fields.
out = model.regenerate(docs, sample_profiles=True, required_fields=["email", "phone_number"],
                       generator=torch.Generator().manual_seed(0))

out.texts             # regenerated documents
out.profile_texts     # the profile each document was conditioned on
out.input_ids         # [B, T]   tokenized documents (right-padded, EOS included; the profile is not part of it)
out.output_ids        # [B, T']  regenerated token ids (right-padded)
out.copy_mask         # [B, T]   True where the source token was copied
out.edits             # per document: list of (original_span_ids, replacement_ids)
out.profile_ids       # [B, P]   the profile prefixes in decoder tokens, EOS included (right-padded)
```

`AutoTokenizer.from_pretrained` against this repo id still works for the tokenizer alone.

Every output is in **document** coordinates: `input_ids`/`output_ids` come with attention masks
(`attention_mask`, `output_attention_mask`), `copy_mask` is `False` at edited and padded positions,
`copy_probabilities` holds the gate's P(copy) per source token, and an edit whose replacement is empty
is a deletion.

`regenerate` raises a `ValueError` when `profiles` does not have exactly one entry per document, when
`profiles` is passed together with `sample_profiles=True`, when neither is given, when `required_fields`
is passed without sampling, or when a profile's text tokenizes to the EOS token (which closes the
profile). `batch_size` chunks long inputs; a `torch.Generator` makes sampled profiles reproducible.

Lower-level entry points: `tokenize_profiles(profiles)` and `sample_profile_ids(n, required_fields=...)`
return EOS-closed profile prefixes in decoder tokens, `document_mask(input_ids, attention_mask)` marks
the document columns of a row, and `forward(input_ids, attention_mask, copy_thr)` runs regeneration on
pre-tokenized `[profile, EOS, document, EOS]` rows.

## Profiles

Profiles are serialized as `key:value; key:value` over these 21 fields, in this order:

```
region, sex, given_name, last_name, email, date_of_birth, age, city, state, postcode, country,
address, national_id, tax_id, passport, driver_license, credit_card_number, card_expiry, cvv,
phone_number, ip_address
```

`model.format_profile(mapping)` renders a dict this way and skips empty fields. Any subset of fields
is valid. The serialized profile is tokenized by the Qwen3 tokenizer (`add_special_tokens=False`),
closed by EOS, and placed before the document in the same row; the model splits the row on its
first EOS.

### Sampled profiles

`sample_profiles=True` draws rows uniformly from the training pool cache recorded in
`config.json` (`profile_pool_path`, an **absolute path on the exporting host**, with
`profile_pool_subsets` and `profile_pool_splits`): 10 673 829 synthetic profiles across the
`profiles` and `mockaroo_profiles` subsets and both their splits. Each cached row already holds the
Qwen3 tokens of the profile's serialization closed by EOS, which is exactly the prefix the model was
trained on, so a sampled profile needs no rendering or tokenization. `required_fields` rejection-samples
until the drawn profile states every named field (up to 1000 draws). Reading the cache needs
`pyarrow`; the files are memory-mapped, so opening the pool touches only their headers. On a host
without the cache, sampling raises `FileNotFoundError` and `profiles=` remains available.

## Architecture

| Component | Details |
|---|---|
| Decoder | Qwen3-0.6B run **bidirectionally**, fully fine-tuned (dense, no adapters), bf16 |
| Conditioning | The serialized target profile as decoder tokens before the document, closed by EOS; positions count from the start of the profile |
| Copy gate | `Linear(1024, 1)` on every document position; edit iff `sigmoid(logit) < copy_thr` |
| Replacement | One pass: `frame_expand` turns each token state of a detected span into `upsample_factor = 2` CTC frames, the tied Qwen3 output head scores those frames, and they are greedily CTC-decoded (collapse repeats, then drop PAD blanks) |

The decoder reads one position per source token: a CTC frame is a transform of a token's own state,
not a sequence position, so nothing is carried through attention merely to be decoded from. Copied
source tokens are preserved exactly; only the tokens inside edited spans change. A span may change
length, up to `upsample_factor` (2) tokens per source token — a longer replacement cannot be
expressed. The gate and the CTC decode read only the document after the row's first EOS; the profile
is never edited or returned as output.

## Training data

The model was trained for one epoch on 1 156 425 documents built from OpenPII and Privasis-Zero
placeholder templates, read as if every document were about one person. Each template is rendered
twice from two independently drawn profiles of the 10.67M-profile synthetic pool (plus generated
anglophone profiles for the English benchmarks' postcodes and state codes): the source profile fills
the input, the target profile fills the label and is written, serialized as above, before the input.
Placeholder types outside the 21 fields keep their template value in both renderings and so supervise
copying. Documents needing more than two CTC frames per source token to state their replacement were
dropped when the corpus was built. The whole decoder, the copy gate and `frame_expand` were trained;
the loss weights of the copy and edit terms were 1.0 each.

## Evaluation

Both tables are this run's own end-of-epoch validation of exactly these weights, not a separate
benchmark run; the sample counts are small.

Gate decisions on the AI4Privacy `pii-masking-300k` English validation split (512 documents, scored
in source-token coordinates, conditioned on a pool profile that states the record's annotated fields):

| copy_thr | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|
| 0.25 | 0.911 | 0.641 | 0.753 | 0.022 |
| 0.35 | 0.907 | 0.656 | 0.762 | 0.023 |
| 0.50 | 0.900 | 0.674 | 0.771 | 0.026 |
| 0.65 | 0.890 | 0.691 | 0.778 | 0.030 |
| 0.75 | 0.881 | 0.704 | 0.783 | 0.033 |

Replacement quality **given gold spans**, over the 194 spans of 32 held-out template documents:
97.4 % of spans are reproduced exactly, token error rate 0.007 against the target values, no empty
replacements, output/target length ratio 1.00. This isolates the CTC head from the gate; end-to-end
regeneration additionally depends on the spans the gate finds.

These gate numbers are conditioned on a profile and do not measure unconditioned PII detection.
AI4Privacy annotates types (e.g. `TIME`, `TITLE`, `PASS`, `USERNAME`) that the 21-field pool does
not cover; those count as copy targets.

## Notes

- The decoder is bidirectional; this is not a causal language model and has no `generate()`.
- Documents and profiles are tokenized with the Qwen3 tokenizer (`add_special_tokens=False`, EOS
  appended to each) and the rows are padded on the left internally. The tokenizer is attached to the
  loaded model as `model.tokenizer`; to load it separately, pass `trust_remote_code=True` to
  `AutoTokenizer.from_pretrained` as well.
- Loading with the default `dtype="auto"` reproduces the training numerics: bf16 throughout.
- Requires `transformers>=5` and `torch`; `pyarrow` only for `sample_profiles=True`.
- `config.json["source_checkpoints"]` records the training checkpoint (path and sha256), the decoder
  revision and the pool cache's manifest summary.
