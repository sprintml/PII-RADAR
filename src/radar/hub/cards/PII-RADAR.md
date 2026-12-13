---
license: apache-2.0
library_name: transformers
pipeline_tag: other
language:
  - multilingual
tags:
  - pii
  - anonymization
  - text-editing
  - privacy
base_model:
  - Qwen/Qwen3-0.6B
---

# PII-RADAR

PII-RADAR rewrites the personally identifiable information (PII) in a document so that it describes
a *different* person, and copies every other token verbatim. The target identity is a profile written
as plain text in front of the document: either one you supply, or one sampled from the 10.67M-profile
pool the model was trained on. The model is released for inference only.

The profile is ordinary context for the decoder: there is no separate encoder, latent or prior.

## Weights

This card describes the `main` revision, whose weights are **not** on the Hub: point `from_pretrained`
at a local export directory, which carries `config.json`, `modeling_radar.py` and `model.safetensors`.
That directory is produced by `src.radar.hub.export` from the text-conditioned PII-RADAR checkpoint.
The model published as `SprintML/PII-RADAR` is revision `pii_radar`, which has its own card
(`PII-RADAR-pii_radar.md`).

```python
from transformers import AutoModel

# a local export directory, not the Hub id: the Hub holds another revision
model = AutoModel.from_pretrained("/path/to/PII-RADAR", trust_remote_code=True).to("cuda").eval()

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
trained on — the cache is rendered through the same chain the training documents were, so a sampled
profile states its address whole, writes about a quarter of the postcodes with letters in and about
half of the IP addresses as IPv6, in the proportions training saw. A sampled profile therefore needs
no rendering or tokenization. `required_fields` rejection-samples until the drawn profile states
every named field (up to 1000 draws). Reading the cache needs `pyarrow`; the files are memory-mapped,
so opening the pool touches only their headers. On a host without the cache, sampling raises
`FileNotFoundError` and `profiles=` remains available.

## Architecture

| Component | Details |
|---|---|
| Decoder | Qwen3-0.6B run **bidirectionally**, fully fine-tuned (dense, no adapters), bf16 |
| Conditioning | The serialized target profile as decoder tokens before the document, closed by EOS; positions count from the start of the profile |
| Copy gate | `Linear(1024, 1)` on every document position; edit iff `sigmoid(logit) < copy_thr` |
| Replacement | One pass: `frame_expand` turns each token state of a detected span into `upsample_factor = 10` CTC frames, the tied Qwen3 output head scores those frames, and they are greedily CTC-decoded (collapse repeats, then drop PAD blanks) |

The decoder reads one position per source token: a CTC frame is a transform of a token's own state,
not a sequence position, so nothing is carried through attention merely to be decoded from. Copied
source tokens are preserved exactly; only the tokens inside edited spans change. A span may change
length, up to `upsample_factor` (10) tokens per source token — a longer replacement cannot be
expressed. The gate and the CTC decode read only the document after the row's first EOS; the profile
is never edited or returned as output.

## Training data

The model was trained for one epoch on 300 000 documents drawn as an even stride over a 2 477 661-document
corpus built from OpenPII and Privasis-Zero placeholder templates, read as if every document were about
one person. The corpus spans **30 languages** (bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, id, it,
ja, ko, lt, lv, ms, nl, pl, pt, ro, sk, sl, sr, sv, tl, vi, zh); 52 % of its documents come from OpenPII
and 48 % from the English Privasis-Zero templates, so 54 % of them are English. The stride is what makes
the slice representative: the corpus is written in source order, so its first 300 000 rows would have been
all OpenPII.

Each template is rendered twice from two independently drawn profiles of the 10.67M-profile synthetic
pool: the source profile fills the input, the target profile fills the label and is written, serialized
as above, before the input. Placeholder types outside the 21 fields keep their template value in both
renderings and so supervise copying. Documents needing more than ten CTC frames per source token to
state their replacement were dropped when the corpus was built. The whole decoder, the copy gate and
`frame_expand` were trained (constant learning rate 1e-4, global batch 128); the loss weights of the
copy and edit terms were 0.1 each.

## Evaluation

Both tables are this run's own end-of-epoch validation of exactly these weights, not a separate
benchmark run; the sample counts are small, and the gate is scored per **token** rather than per
annotated span.

Gate decisions on the AI4Privacy `pii-masking-300k` **English** validation split (512 documents, scored
in source-token coordinates, conditioned on a pool profile that states the record's annotated fields) —
the training mixture is multilingual, this benchmark is not:

| copy_thr | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|
| 0.25 | 0.893 | 0.810 | 0.850 | 0.034 |
| 0.35 | 0.883 | 0.835 | 0.858 | 0.039 |
| 0.50 | 0.871 | 0.864 | 0.867 | 0.045 |
| 0.65 | 0.858 | 0.888 | 0.873 | 0.052 |
| 0.75 | 0.846 | 0.904 | 0.874 | 0.058 |

Replacement quality **given gold spans**, over the 212 spans of 32 held-out template documents:
87.3 % of spans are reproduced exactly, token error rate 0.036 against the target values, no empty
replacements, output/target length ratio 1.00. This isolates the CTC head from the gate; end-to-end
regeneration additionally depends on the spans the gate finds.

These gate numbers are conditioned on a profile and do not measure unconditioned PII detection.
AI4Privacy annotates types (e.g. `TIME`, `TITLE`, `PASSWORD`, `USERNAME`) that the 21-field pool does
not cover; those count as copy targets, and at `copy_thr = 0.5` the model edits 25 % of their tokens
anyway — most often `USERNAME` (67 %) and `ADDRESS_SECONDARY` (49 %), least often `DATE` (1.5 %).

## Notes

- The decoder is bidirectional; this is not a causal language model and has no `generate()`.
- Documents and profiles are tokenized with the Qwen3 tokenizer (`add_special_tokens=False`, EOS
  appended to each) and the rows are padded on the left internally. The tokenizer is attached to the
  loaded model as `model.tokenizer`; to load it separately, pass `trust_remote_code=True` to
  `AutoTokenizer.from_pretrained` as well.
- Loading with the default `dtype="auto"` reproduces the training numerics: bf16 throughout.
- Requires `transformers>=5` and `torch`; `pyarrow` only for `sample_profiles=True`.
- `config.json["source_checkpoints"]` records which revision of PII-RADAR the directory holds, the
  training checkpoint (path and sha256), the decoder revision and the pool cache's manifest summary.
  This card describes the `main` revision; read that key before trusting it of another build.
