---
license: apache-2.0
library_name: transformers
pipeline_tag: other
language:
  - bg
  - cs
  - da
  - de
  - el
  - en
  - es
  - et
  - fi
  - fr
  - hr
  - hu
  - id
  - it
  - ja
  - ko
  - lt
  - lv
  - ms
  - nl
  - pl
  - pt
  - ro
  - sk
  - sl
  - sr
  - sv
  - tl
  - vi
  - zh
tags:
  - pii
  - pii-detection
  - anonymization
  - privacy
  - text-editing
base_model:
  - Qwen/Qwen3-0.6B
datasets:
  - ai4privacy/pii-masking-openpii-1.5m
  - nvidia/Privasis-Zero
---

# PII-RADAR

PII-RADAR is a PII scrubber that replaces instead of redacting. It finds the personally identifiable
information (PII) in a document and rewrites each value into a realistic one of the same type, taken from a
synthetic identity and written in the format of the value it replaces. Every other token is copied verbatim.
Detection and replacement take one forward pass of a 0.6B-parameter model.

This repository holds the model of the paper *PII-RADAR: Rapid Detection and Replacement for PII Scrubbing*
(under review at ICLR 2027): the weights, the standalone inference code and the tokenizer. Training,
evaluation and the data pipelines are in the [code repository](https://github.com/sprintml/regen_train).

Why replace: a language model trained on scrubbed data leaks the PII the scrubber missed *more* than it would
have without scrubbing, because those few values are the only real ones left. Realistic, diverse replacements
remove most of that increase (see [Evaluation](#evaluation)).

## Usage

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("SprintML/PII-RADAR", trust_remote_code=True).to("cuda").eval()

docs = ["Contact Ann Lee at ann.lee@example.org or +1 415 555 0134.", "I live in San Francisco, USA."]
profile = (
    "region:DE; sex:male; given_name:Jonas; last_name:Keller; email:jonas.keller@posteo.de; "
    "date_of_birth:1984-03-17; age:42; city:Leipzig; state:Sachsen; postcode:04109; country:Germany; "
    "address:Nikolaistraße 18, 04109 Leipzig, Germany; national_id:65 170384 K 042; tax_id:81 372 495 016; "
    "passport:C4VK9T2L7; driver_license:B072RRE2I55; credit_card_number:5275 0401 2289 6643; "
    "card_expiry:08/29; cvv:417; phone_number:+49 341 2639 4471; ip_address:84.132.17.203"
)

out = model.regenerate(docs, profiles=[profile, profile], copy_thr=0.95)
out.texts
# ['Contact Jonas Keller at jonas.keller@posteo.de or +49 341 2639 4471.',
#  'I live in Leipzig, Germany.']
```

`trust_remote_code=True` runs `modeling_radar.py` from this repository, which needs only `torch` and
`transformers>=5`. The tokenizer is loaded with the model and attached as `model.tokenizer`.

`regenerate` takes one profile per document, as a `key:value; key:value` string or a field mapping, and
returns:

```python
out.texts               # the documents with their PII replaced
out.edits               # per document: (original_span_ids, replacement_ids) pairs, in order
out.copy_mask           # [B, T]  True where the source token was copied
out.copy_probabilities  # [B, T]  the gate's P(copy) per source token
out.input_ids           # [B, T]  the tokenized documents (right-padded, EOS included)
out.output_ids          # [B, T'] the regenerated token ids (right-padded)
out.profile_texts       # the profile each document was conditioned on
```

Everything is in document coordinates: `input_ids` and `output_ids` come with `attention_mask` and
`output_attention_mask`, `copy_mask` is `False` at edited and padded positions, and an edit whose replacement
is empty is a deletion. `batch_size=` chunks a long list of documents. The model does not split documents:
cut long ones into pieces yourself.

### The copy threshold

A token is treated as PII, and rewritten, when the gate's `P(copy)` is below `copy_thr`. The threshold
stored in `config.json` is 0.5. **The paper's numbers use `copy_thr=0.95`**, which finds more PII at the
price of editing more non-PII tokens; pass it per call as above, or set `model.config.copy_thr` once.

To only detect, read `out.copy_mask` or `out.copy_probabilities` and ignore the rewritten text. The gate is
binary: it says whether a token is PII, not which type it is.

## Profiles

A profile is serialized as `key:value; key:value` over these 21 fields, in this order:

```
region, sex, given_name, last_name, email, date_of_birth, age, city, state, postcode, country,
address, national_id, tax_id, passport, driver_license, credit_card_number, card_expiry, cvv,
phone_number, ip_address
```

`model.format_profile(mapping)` renders a dict this way and skips empty fields. **State every field.** The
training profiles state nearly all of them, and a detected value whose type the profile lacks is not left
alone: it is rewritten into a truncated or garbled string. The model adapts the value to the document: the
profile above replaces `San Francisco, USA` with its city and country alone, and a date of birth is written
in the format of the date it replaces.

### Sampling profiles from the pool

In the paper every document is conditioned on a profile drawn at random from a pool of 10.67M validated
synthetic identities, which is what makes the replacements diverse across a dataset.
`model.regenerate(docs, sample_profiles=True, required_fields=[...], generator=...)` does that draw, but
**the pool is not part of this repository** (its cache is 14 GB). `config.json` records the pool's path on
the machine that exported the model, so on any other host sampling raises `FileNotFoundError`.

To sample, build the pool cache with the code repository
(`bash bash_scripts/cache/precompute_10m_profiles.bash`) and point the model at it:

```python
model = AutoModel.from_pretrained("SprintML/PII-RADAR", trust_remote_code=True,
                                  profile_pool_path="/path/to/10M_profiles_rendered_v1_qwen3_0.6B")
out = model.regenerate(docs, sample_profiles=True, copy_thr=0.95)
```

Reading the cache needs `pyarrow`. Without the pool, pass `profiles=`: one profile for a document, and a
different one for each document if the replacements should not repeat across a dataset.

## Architecture

| Component | Details |
|---|---|
| Decoder | Qwen3-0.6B run **bidirectionally**, frozen, with rank-64 LoRA adapters (alpha 64) on the query, key, value and output projections of every attention layer; the adapters are stored unmerged beside the stock weights |
| Conditioning | The serialized target profile as decoder tokens before the document, closed by EOS: a row is `[profile, EOS, document, EOS]` |
| Copy gate | `Linear(1024, 1)` on every document position; a token is edited iff `sigmoid(logit) < copy_thr` |
| Replacement | Each maximal run of edited tokens is a span. `frame_expand` (`Linear(1024, 10 × 1024)`) turns each of its token states into 10 CTC frames, the Qwen3 output head scores the frames, and they are greedily CTC-decoded (collapse repeats, drop PAD blanks) |

The decoder reads one position per source token: a CTC frame is a transform of a token's own state, not a
sequence position, so the backbone is run once and nothing is generated autoregressively. PAD is the CTC
blank, so the objective adds no vocabulary row. A replacement may be shorter or longer than the span it
replaces, up to 10 tokens per source token. The gate and the CTC decode read only the document; the profile
is never edited or returned.

## Training

One epoch, 20,086 steps at a global batch of 128, over 2.57M documents:

- 2,477,661 documents built from the placeholder templates of OpenPII-1.5M and Privasis-Zero, in **30
  languages** (bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, id, it, ja, ko, lt, lv, ms, nl, pl, pt, ro,
  sk, sl, sr, sv, tl, vi, zh). 52% of them come from OpenPII and 48% from the English Privasis-Zero
  templates, so 54% are English.
- 93.3k of those templates rendered again with one IP address inserted in front of a random word away from
  other PII. The templates annotate 4.7k IP addresses against 1.82M phone numbers, and without the top-up
  the model takes IP addresses for phone numbers.

Each template is filled twice, from two profiles drawn independently from the 10.67M-profile pool: the
source profile fills the input document, and the target profile fills the label and is written before the
document. Both renderings use the same format for a value (one of 10 address arrangements, one of 16
date-of-birth formats, ...), which is how the model learns to keep the format of what it replaces.
Placeholder types outside the 21 fields keep their template value in both renderings and so supervise
copying. All PII in training is synthetic.

The LoRA adapters (learning rate 3e-4), the copy gate and `frame_expand` (1e-4) were trained with a cosine
schedule in bf16; the stock decoder weights stayed frozen. The loss is the gate's binary cross-entropy,
weighted 0.1 on copied tokens and 2.0 on PII tokens, plus the CTC loss of every PII span at weight 1. The
CTC loss is computed on the annotated spans, whatever the gate predicts.

## Evaluation

All numbers are from the paper, measured on these weights at `copy_thr=0.95`, with each document
conditioned on a profile sampled from the pool.

### Detection

Seven public benchmarks, their labels mapped onto one taxonomy of 18 PII types. A span counts as found only
if every one of its tokens is flagged; token-level scores use Unicode (ICU) word segments.

| Benchmark | Span recall | Token recall |
|---|---:|---:|
| Nemotron-PII | 0.978 | 0.979 |
| PII-Masking-300k | 0.947 | 0.926 |
| Privasis-Zero hard | 0.696 | 0.619 |
| Privasis-Zero vanilla | 0.660 | 0.587 |
| REDACT | 0.829 | 0.828 |
| SPY legal | 0.980 | 0.991 |
| SPY medical | 0.976 | 0.989 |
| **Pooled** | **0.936** | **0.923** |

This is the highest span recall of the eight scrubbers compared on five of the seven benchmarks, and the
highest pooled recall (the runner-up, Anonymizer 4B, has 0.884 / 0.888).

Precision and F1 on the three benchmarks whose annotations are complete (SPY and Privasis-Zero annotate
only part of the PII in a document, so a correct detection of the rest counts against precision there):

| Benchmark | Span precision | Token precision | Span F1 | Token F1 |
|---|---:|---:|---:|---:|
| Nemotron-PII | 0.820 | 0.874 | 0.892 | 0.923 |
| PII-Masking-300k | 0.699 | 0.759 | 0.804 | 0.834 |
| REDACT | 0.564 | 0.689 | 0.671 | 0.752 |
| **Pooled** | **0.715** | **0.788** | **0.811** | **0.850** |

### Speed

28.25k characters per second on one NVIDIA A40 over the seven benchmarks, timed end to end (tokenization,
profile sampling, inference, decoding, text reassembly; batches of 32 documents, 4 on the long ones). That
is 2.9 to 10.4 times faster than the four other rewriting scrubbers measured.

### Replacements

Over the replacements written for correctly detected PII on the seven benchmarks: 92.3% are well-formed for
their type (the benchmarks' own values: 94%), none is a placeholder, and the ten most frequent values
account for 0.07% of all replacements. Other rewriting scrubbers write placeholders for 38 to 78% of theirs.

### Leakage of missed PII

For an LLM trained on scrubbed data, a membership inference attack on the PII the scrubber missed reaches a
TPR of 11.6% at 1% FPR under PII-RADAR, against 7.3% with no scrubbing and 27.1% under the best baseline
(Anonymizer 4B).

## Limitations

- **Scrubbed is not anonymized.** The model misses PII (pooled recall 0.92, and about 0.6 to 0.7 on the long
  Privasis-Zero records), and what it misses stays in the text. It also edits some non-PII tokens,
  increasingly so as `copy_thr` rises.
- **One identity per document.** Every person in a document is rewritten towards the same profile, so a
  document about several people ends up describing one.
- **Synthetic PII only.** The model was trained and evaluated on synthetic values; how the results carry
  over to real PII has not been tested.
- **The profile has to cover what the document contains.** A detected value whose type the profile does not
  state, or that lies outside the 21 fields, has no target and comes out truncated or garbled.
- **A replacement is at most 10 times its span**, in tokens.
- Inference only: this is not a causal language model and has no `generate()`.

## Provenance

`config.json["source_checkpoints"]` records the training checkpoint (path and sha256 on the exporting
host), the revision of Qwen3-0.6B the adapters sit on, and the manifest summary of the profile pool. The
model is revision `pii_radar` of the code repository's `src/radar/hub/releases.py`. Loading with the default
`dtype="auto"` reproduces the training numerics: bf16 weights, float32 adapters.

## Citation

```bibtex
@inproceedings{kowalczuk2027piiradar,
  title     = {{PII-RADAR}: Rapid Detection and Replacement for {PII} Scrubbing},
  author    = {Kowalczuk, Antoni and Marek, Bart{\l}omiej and Thakkar, Om and Dziedzic, Adam and Boenisch, Franziska},
  booktitle = {Under review at the International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
