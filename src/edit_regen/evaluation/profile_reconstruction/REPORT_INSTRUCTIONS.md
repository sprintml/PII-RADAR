# How to write the reconstruction report from these artifacts

You are reading this inside the master directory of one profile-reconstruction
evaluation. Everything needed for the report is in this directory. Write the
report as a markdown file under `reports/` in the repository root, named after
the `experiment_name` in `manifest.json`.

## What is here

```
manifest.json        provenance and protocol — cite from this, never guess
decode/<spec>/       raw Arrow shards (token ids); you do not need to read these
metrics/*.csv        every number the report should quote
```

| CSV | One row per | Use it for |
|---|---|---|
| `route_summary.csv` | route | the headline reconstruction table |
| `field_accuracy.csv` | route × field | per-field value accuracy and the largest gaps between routes |
| `validity.csv` | route × flag | serialization validity of the decoded text |
| `per_profile.csv` | profile × route | distributions, tails, and any per-profile claim |
| `examples.csv` | example profile × route | verbatim target-vs-decoded text blocks |
| `posterior_summary.csv` | the cohort (variational runs only) | posterior-vs-`N(0,I)` diagnostics |
| `posterior_coordinates.csv` | latent coordinate (variational runs only) | active-dimension and per-coordinate claims |
| `retrieval.csv` | the probe | the cross-loss retrieval control |
| `field_diversity.csv` | route × source × identifier field | whether predictions collapse onto a few values |
| `field_format.csv` | route × source × identifier field | whether predictions still take a format the corpus uses |
| `field_format_templates.csv` | route × source × field × rank | the top templates behind those rates |

`posterior_summary.csv` and `posterior_coordinates.csv` exist only for
variational checkpoints. `retrieval.csv` exists only when the probe was enabled.
The three identifier tables exist only when the run's schema states identifier
fields; the two `field_format*` tables additionally require that a mined
template inventory was passed to the metrics phase (`manifest.json` records it
under `metrics.format_inventory`). Say a diagnostic was not computed rather
than omitting it silently.

## The identifier tables

`metrics.scored_fields` in `manifest.json` lists the fields these cover. They
exist because per-token accuracy cannot separate two very different failures on
a near-random identifier: a decoder that varies its guess and gets the digits
wrong scores the same as one that emits a single memorized string every time.

Every one of these tables has a **`source` column**, and it is the whole point:

- `source=target` rows are the ground truth's own values, scored by the same
  code. There is one such block, on the pseudo-route `target`.
- `source=predicted` rows are the model's, one block per route.

**Never quote a predicted number without its `target` counterpart.** A
`distinct_ratio` of 0.13 is collapse if the target's is 1.0 and is simply the
field's nature if the target's is 0.19. A `template_match_rate` of 0.91 is a
near-perfect score when the target reaches 0.94 — that ceiling is the mined
inventory's coverage, not the model's limit — and a poor one when the target
reaches 1.0. Report both, and say which comparison you are making.

Columns worth knowing:

- `distinct_ratio`, `top1_share`, `effective_support` (`exp(entropy_nats)`) —
  the collapse evidence. `effective_support` is the more readable of the three:
  it is roughly how many distinct values the predictions behave like.
- `template_match_rate` — the fraction of predicted values whose run-length
  character-class template was seen in the mined training rows.
  `relaxed_template_match_rate` merges digits and letters into one class and is
  the meaningful variant for hex-valued fields such as `mac_address`, where the
  strict template varies with the draw rather than the format.
  `region_template_match_rate` requires the template to be one the field takes
  *in that profile's own region*, so it catches a plausible identifier attached
  to the wrong country.
- `template_unseen_mass` — the share of predictions in a template the ground
  truth never produced.

Templates are format skeletons (`D4-D4-D4-D4`), never values, so they are safe
to quote verbatim; the tables carry no raw field value anywhere.

## Route names

| Route | Meaning |
|---|---|
| `posterior_mean` | decoded from the posterior mean — the fidelity number |
| `posterior_draw_{k}` | decoded from a row-keyed draw `mu + sigma * eps` |
| `shuffled_posterior_mean` | control: each profile decoded from another profile's mean |
| `deterministic` | non-variational run's single encode→decode route |
| `shuffled_deterministic` | the same control for a non-variational run |

The shuffled route is a **control, not a result**. Its purpose is to show that
the decoder is genuinely using the latent: a small gap between it and the real
route means the decoder is largely ignoring its conditioning. Report the gap,
and do not present the control's accuracy as a model capability.

## Structure the report should follow

1. **Decision** — two or three sentences stating what this checkpoint does on
   held-out profiles, quoting overall and value accuracy from
   `route_summary.csv`. Say plainly whether it is a usable reconstructor.
2. **Checkpoint and protocol** — from `manifest.json`: checkpoint path and
   `checkpoint_sha256`, `cache_manifest_sha256`, `eval_tasks`, `profiles`,
   `heldout_split_rows`, `requested_profiles`, `seed`, `routes`, `shard_count`,
   and the decoder tokenizer repository and revision. State that decoding is a
   single bidirectional pass at source canvas lengths with no token sampling.
3. **Held-out reconstruction** — the `route_summary.csv` table.
4. **Per-field accuracy** — from `field_accuracy.csv`, with the largest
   posterior-mean-versus-draw or route-versus-control gaps called out.
5. **Serialization validity** — from `validity.csv`. Note that `parse_valid` is
   stricter than `schema_valid`: it also requires decode validity and an exact
   text and token round trip. `complete_schema` additionally requires all 20
   fields.
6. **Posterior diagnostics** (variational only) — from `posterior_summary.csv`,
   each figure beside its ideal standard-normal value. State explicitly that
   the aggregate variance comes from the law of total variance
   `Var_x(mu) + E_x[sigma^2]` and is a marginal diagnostic: it does not show
   that the joint aggregate posterior is Gaussian or independent. The
   `coordinate` axis of `posterior_coordinates.csv` is the posterior flattened
   over slots, so its length is `latent_slots * latent_width` from
   `manifest.json`; quote that geometry rather than calling it the model's
   latent width when there is more than one slot.
7. **Identifier fields** (when the tables exist) — for the fields in
   `metrics.scored_fields`, say whether low accuracy comes with collapse
   (`field_diversity.csv`) or with format loss (`field_format.csv`), each figure
   beside its `source=target` counterpart. A field can fail on accuracy while
   passing both, which means the decoder is producing well-formed, varied, wrong
   identifiers; say so plainly rather than reporting the accuracy alone.
8. **Latent-use controls** — the shuffled-route gap and, when present,
   `retrieval.csv`. The identifier tables carry the shuffled route too: a field
   whose predicted distribution barely moves between the real and shuffled
   routes is not being reconstructed at all.
9. **Actual reconstructions** — verbatim fenced blocks from `examples.csv`.
   State that these rows were selected by position before any output was seen.
10. **Interpretation and limitations** — what the protocol does and does not
   measure.

## Rules

- **Quote every number from the CSVs at the precision they carry.** Do not
  round to two decimals; the reference reports use four to six.
- **Never invent, interpolate, or estimate a number.** If a quantity is not in
  these files, say it was not measured.
- **Do not compare against other checkpoints** unless their own
  `reconstruction_eval` CSVs are given to you as well. A remembered figure from
  an earlier report is not evidence.
- **Make no claims about unconditional generation, prior sampling,
  memorization, or privacy.** This pipeline decodes only from encoded held-out
  profiles and produces no artifact that could support such a claim.
- **Do not describe training dynamics** (loss curves, KL warmup, epochs, W&B
  history). None of it is in this directory.
- Accuracy columns are fractions in `[0, 1]`. Convert to percentages if you
  prefer, but state the unit and stay consistent.
- `per_profile.csv` boolean columns are `0`/`1` integers.
- If a route's rows are missing or a table is empty, report that as a gap in the
  evaluation rather than working around it.
