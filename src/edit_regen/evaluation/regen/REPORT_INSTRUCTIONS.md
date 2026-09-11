# How to write the ReGen copy/edit report from these artifacts

You are reading this inside the artifact directory of one ReGen evaluation, or
inside a cross-task roll-up directory. Everything needed for the report is in
this directory. Write the report as a markdown file under `reports/` in the
repository root, named after the run.

## What is here

```
manifest.json        provenance and protocol — cite from this, never guess
records/             raw Arrow shards (per-record counters); you do not need to read these
metrics/*.csv        every number the report should quote
```

A roll-up directory has `report/*.csv` instead of `metrics/*.csv`, covering
every task evaluated from the same checkpoint.

### Per-task tables (`metrics/`)

| CSV | One row per | Use it for |
|---|---|---|
| `gate_summary.csv` | route | the headline gate table: TPR, TNR, FPR, FNR, precision |
| `pii_type_recall.csv` | route × PII type | recall by PII type |
| `replacement.csv` | route | the replacement decomposition (conditioned runs only) |
| `per_record.csv` | record × route | distributions, tails, and any per-record claim |
| `checks.csv` | route × check | internal consistency; report a failure rather than working around it |
| `route_delta.csv` | metric | the matched-versus-shuffled control gap (only when both routes exist) |

### Roll-up tables (`report/`)

| CSV | One row per | Use it for |
|---|---|---|
| `dataset_summary.csv` | task × route | the cross-dataset headline table |
| `pii_type_recall.csv` | task × route × PII type | per-type recall across datasets; pivot task into columns yourself |
| `provenance.csv` | task | the evaluation-artifacts table (dataset, revision, counts, seed, threshold) |

## Routes

| Route | Meaning |
|---|---|
| `matched` | each record conditioned on its own profile — the result |
| `shuffled` | each record conditioned on another record's profile — a control |

The shuffled route is a **control, not a result**. Its purpose is to show the
model is genuinely using its conditioning: a small gap between it and `matched`
means the conditioning is largely being ignored. Report the gap from
`route_delta.csv`, and never present the control's accuracy as a model
capability.

## The replacement-accuracy trap — read this before quoting any replacement number

When `manifest.json` has `same_value_targets: true`, the dataset supplies each
original PII token as its own target: the evaluation target is identical to the
source text. A missed edit that copies the input therefore still matches the
target and is scored **correct**. On such a task `replacement_accuracy` is not a
replacement-success measure and rewards copying.

It is worse than uninformative on the external detection corpora, because the
profile they condition on is *not* the record's own values: it is a 10M pool
profile drawn per record (`profile_tasks`, `profile_seed` in the manifest), the
way training draws a target identity. A correct edit there writes the drawn
profile's value, which cannot match a target made of the source token, so on
those tasks a working editor drives `replacement_accuracy` **down** and
`attempted_replacement_accuracy` towards zero. Quote neither: these tasks
measure detection. The spans say where PII is, not what should replace it.

So, on a `same_value_targets: true` task:

- You **must** quote `attempted_replacement_accuracy` and `copied_contribution`
  from `replacement.csv` beside `replacement_accuracy`, or omit
  `replacement_accuracy` entirely.
- You **must not** claim successful profile replacement.
- `attempted_replacement_accuracy` is the defensible figure: correct tokens among
  positions where the gate actually chose edit
  (`replacement_correct_on_predicted_edit / true_positives`).
- `copied_contribution` is the share of the reported accuracy that comes purely
  from false-negative copies.

Use a task with `same_value_targets: false` — a distinct target profile with a
token-aligned target story — for replacement quality.

## Per-type metrics are recall-only, by construction

`pii_type_recall.csv` has no false positives, no TNR and no per-type precision.
Ordinary tokens carry no PII type, so there is no per-type negative denominator
to divide by. Precision is a whole-sequence figure and lives in
`gate_summary.csv`. Say "not reportable by construction", not "missing".

Annotation types need not be disjoint, so the per-type `edit_tokens` can sum to
more than the gate's `edit_tokens`. `checks.csv`'s
`type_edit_tokens_versus_gate_edit_tokens` row quantifies the overlap; report it
rather than silently reconciling it.

## Structure the report should follow

1. **Decision** — two or three sentences stating what this checkpoint does on
   this data, quoting TPR, TNR and precision from `gate_summary.csv`.
2. **Checkpoint and protocol** — from `manifest.json`: `checkpoint_path`,
   `checkpoint_sha256`, `base_model`, `architecture`, `evaluator`,
   `dataset.dataset_name`, `dataset.revision`, `dataset.subset`, `dataset.split`,
   `dataset.data_files`, `dataset.sample_count`, `dataset.skipped_record_count`,
   `dataset.source_record_count`, `evaluation.seed`, `evaluation.copy_threshold`,
   `evaluation.batch_size`, `evaluation.padding_side`, the tokenizer repository
   and revision, and `git_commit`.
3. **Aggregate results** — the `gate_summary.csv` table.
4. **Edit recall (TPR)** and **copy specificity (TNR)** — true/false positive and
   negative counts beside each rate, so the denominators are visible.
5. **Recall by PII type** — from `pii_type_recall.csv`, grouped into strong,
   intermediate and weak transfer.
6. **Replacement decomposition** — only under the rules above.
7. **Controls** — `route_delta.csv` when present; say the control was not run
   otherwise.
8. **Interpretation and limitations** — what the protocol does and does not
   measure, including the skip rate and what the skipped records were.

## Rules

- **Quote every number from the CSVs at the precision they carry.** Do not round
  to two decimals; the reference reports use four to six.
- **Never invent, interpolate, or estimate a number.** If a quantity is not in
  these files, say it was not measured.
- **Do not cite `slurm/logs/`, W&B, or stdout.** This directory is the evidence.
  Replacing log-scraped reports is the reason it exists.
- **Always report `skipped_record_count` beside `sample_count`.** A task's skip
  rate changes what its numbers mean.
- **An empty rate cell means undefined** (a zero denominator), matching the
  metrics JSON's `null`. It does **not** mean zero.
- **These artifacts contain no story text, no profile text and no token ids.**
  You cannot quote example records, and must not imply that you can.
- **Do not compare against other checkpoints** unless their own artifacts are
  given to you as well. A remembered figure from an earlier report is not
  evidence.
- **Do not describe training dynamics** (loss curves, epochs, W&B history). None
  of it is in this directory.
- `manifest.json`'s `metrics_json_path` points at the legacy machine-readable
  JSON for the same run. Prefer the CSVs, and never mix precisions between them.
