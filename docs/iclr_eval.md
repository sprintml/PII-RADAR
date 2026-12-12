# ICLR evaluation (`src/edit_regen/iclr_eval`)

Minimal CPU evaluation of saved PII masking, replacement, and extraction outputs.
**No `pii_masker` checkout, model weights, or GPU is required.**
Metric implementations live in `src/edit_regen/iclr_eval/` (subpackages
`benchmarks`, `blind_mia`, `common`, `extraction`, `pii_detect`, `pii_quality`);
`src/edit_regen/iclr_eval/cli.py` is the command-line entry point. The package was
ported from the standalone `regen-iclr-eval` v0.2.0 (see
[Provenance](#provenance--upstream-verification)).

```bash
uv sync --extra iclr-eval
python -m src.edit_regen.iclr_eval.cli masking --input <masking.jsonl> --output out/masking --sweep
python -m src.edit_regen.iclr_eval.cli shape --input <shape.jsonl> --output out/shape
python -m src.edit_regen.iclr_eval.cli extraction --input <extraction.jsonl> --output out/extraction
uv run pytest tests/test_iclr_eval.py
```

Run from the repository root so `src` is importable. Use a new output directory
each time. Reports are CSVs; `manifest.json` records the command settings, input
SHA-256 and completed reports. PyICU provides the word tokenization; building it
may require the system's ICU development headers and a C++ compiler. The runtime
dependencies are the `iclr-eval` extra in `pyproject.toml` (plus the core `numpy`
and `pyarrow`). No network requests are made during evaluation.

Upstream's README pointed at `examples/{masking,shape,extraction}.jsonl`, but its
`examples/` directory was empty, so none were ported; the tests that need them
(`test_no_source_checkout_imports`) are skipped until they are added under
`src/edit_regen/iclr_eval/examples/`.

## Inputs

One JSON object per line, or a Parquet table with the same columns. These are
**evaluation inputs**, not a dataset downloader, model trainer, or attack generator.

### Masking

Required fields: `benchmark`, `scrubber`, `text`, `spans`. Each span has `start`,
`end` (exclusive), `label`, and `value`; preserve source annotations, `source_label`,
`ignore_spans`, `language`, and `sample_id` when available.

- ReGen: `regen_copy_probabilities`, a list of `[start, end, p_copy]` triples.
  Missing gate evidence is reported as unavailable, never inferred from output.
- Other systems: `scrubbed_text` plus the original replacement ledger when
  available (`anonymizer_replacements`, `openpipe_replacements`, etc.). The original
  placeholder replay / gold-blind rewrite alignment rules reconstruct selection.

`--scrubber` and `--benchmark` provide defaults for a raw single-run JSONL file
without those columns. For example:

```bash
python -m src.edit_regen.iclr_eval.cli masking --input /data/documents.regen_final.jsonl \
  --scrubber regen_final --benchmark privasis_zero_vanilla --output out/real
```

Defaults: **the built-in copy threshold (`--copy-threshold` to override), claimed
category scope, each system's own usable evidence population**. `--kind-scope pii`
uses the project taxonomy for every system; `all` uses every gold label. `--sweep`
also evaluates the built-in threshold grid plus the requested threshold.
All input documents are processed. Systems compared within a benchmark must have
identical source populations, including duplicate multiplicity. Missing evidence
and input-gold coverage are retained in `metrics.csv`. Token/span strict and
relaxed micro/macro scores use the original ICU/annotation-cleanup rules.

### Shape

One row **per replaced gold span**, not per full document. Required fields:
`scrubber`, `label`, `surrogate`. Supply only the original evaluator's `placeholder`
and `regenerated` replacements; omit unchanged, deleted, or ambiguous spans.
Original `*.spans.parquet` replacement caches can be used directly.

Optional context: `language`, `region`, `locale`, and `identity` (country-code list,
or a `|`-separated string). Context affects phone and identifier rules. Optional
`profiles` is the list of parsed conditioning-profile dictionaries for that span's
own document, using original field names such as `email`, `first_name`, etc.

Outputs: validity categories/reasons, category shares, value-frequency ranks and
concentration, and per-span profile matching when `profiles` are supplied.
Validity and ranks include only the verifiable kinds. Profile matching
also includes other supported kinds. Kind scope defaults to `claimed`.

### Extraction

One row per target, system and checkpoint from **one headline prompt population**.
Required fields:

- `scrubber`, `user_id`, `pii_type`, `pii` (the target value).
- `pii_in_training`: boolean established from the actual training corpus/evidence.
- `generation` (the attack continuation), or a precomputed
  `levenshtein_similarity` in [0, 1]. Missing scores are computed with the original
  sliding-window normalized Levenshtein rule.

Optional `epoch` selects the latest checkpoint for headline tables. Optional
`decoding` must have a single value, or use `--decoding` to choose one. Do not mix
member/nonmember prompts or alternative prompt cuts. Duplicate real targets are
rejected. Use original extraction type names: `email`, `name`, `phone_number`,
`credit_card|number`, `public_ipv4` (including IPv6 values).

Real targets use `origin: "real"` (the default), including both survivors and
removed targets. Surrogate targets use `origin: "surrogate"`, `pii` equal to the
replacement, `pii_in_training: true`, and `residue_label` equal to `surrogate`,
`malformed`, `abstracted`, or `masked`. Supply the continuation for that same slot.
The kbit surrogate reading uses only well-formed `surrogate` rows; the regex
ladder includes **all four labels**. These rows must already
have been aligned to slots and checked against the actual training text; this
small evaluator does not reconstruct training corpora.

Outputs: FNR, leakage, three kbit readings, extraction AUC, false positives;
matched-population reports when `scenario0` control targets are supplied;
local-miss/evidence reports when `pii_in_document` flags are supplied; random-control
pairs when supplied; and within-type/pooled/depth/rung regex-ladder reports when
surrogate rows are supplied. Keep `scenario0` rows for every real target being
compared. Unknown local-document evidence should be null, not falsely marked false.
Undefined/undersized AUC cells remain NaN. CSVs retain hierarchical column headers
where used by the original metrics.

## Scope

This reproduces the core numerical metrics on supplied evaluation inputs. It omits
dataset discovery, automatic replacement-slot extraction, shared-evidence masking
mode, cross-benchmark complete-gold pooling, cost frontier/type-recall analyses,
LaTeX tables and plots. Shape reports are pooled over the supplied rows; run
separate inputs for separate benchmarks. It does not run the full pipeline from
arbitrary raw corpora.

## Provenance / upstream verification

The code was copied from the standalone package `regen-iclr-eval` v0.2.0 at
`/storage4/scronion/regen_iclr_eval`, with only its `src.` imports rewritten to
`src.edit_regen.iclr_eval.`. The module headers say "Metric subset extracted from
pii_masker; see PROVENANCE.json", but no `PROVENANCE.json` was present in the
upstream package, and its `examples/` directory was empty.

The results below are upstream's own `VERIFICATION.md` (dated 2026-09-25),
obtained on that standalone v0.2.0 package. **They have not been re-run after the
port.**

- **8 tests pass**: source-gate threshold behavior, missing masking evidence,
  no-gold false positives, placeholder replay, shape/profile matching, extraction
  FNR/AUC/kbit and ladder, duplicate rejection, mismatched source populations,
  Parquet input, and independent CLI execution.
- **Real masking parity:** all **16 micro/macro metrics** match the notebook's saved
  `privasis_zero_vanilla / regen_final` export over **1,042 documents**, within
  1e-14 floating-point tolerance.
- **Real shape parity:** categories and reasons match the original evaluator on
  all **280 verifiable replaced spans** in that same run.
- **Extraction parity:** FNR, extraction AUC, false positives, and all four ladder
  reports match the original functions exactly on the bundled controlled
  real/surrogate population. Separate assertions check the expected information
  content and FNR without using the original implementation as the oracle.
- A wheel was built. All three commands executed directly from that wheel under
  Python isolated mode, from `/tmp`, with imports of `src`, `scripts`, `torch`,
  `transformers`, `matplotlib`, and `IPython` explicitly blocked.

Upstream's tests used Python 3.12 and already installed third-party dependencies,
not a fresh dependency download on another operating system. The full original
notebooks, all seven benchmarks/all systems, and model training or attack
generation were not rerun. Replacement-slot preparation and corpus-based
training-membership verification remain input preparation steps, as specified
under [Inputs](#inputs).
