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
uv run pytest tests/iclr_eval
```

Run from the repository root so `src` is importable. Use a new output directory
each time. Reports are CSVs; `manifest.json` records the command settings, input
SHA-256 and completed reports. PyICU provides the word tokenization; building it
may require the system's ICU development headers and a C++ compiler. The runtime
dependencies are the `iclr-eval` extra in `pyproject.toml` (plus the core `numpy`
and `pyarrow`). No network requests are made during evaluation.

The tests in `tests/iclr_eval` skip where the extra is not installed. The masking
metrics (and the CLI tests that run them) additionally need the exact runtime
`selection_tokens` pins, PyICU 2.16.2 built against ICU 73.1, and skip with that
reason otherwise; the shape, extraction and generic-token tests do not need ICU.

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

**Incomplete gold.** SPY (`spy_legal`, `spy_medical`) and Privasis-Zero
(`privasis_zero_hard`, `privasis_zero_vanilla`) annotate one person per document, so
other people's PII is scored as false positives: their precision and F1 measure
the annotation, not the system (recall is unaffected). Every `metrics.csv` row
carries an `incomplete_gold` flag. `metrics.csv` keeps their values (the original
tables print them in gray); `sweep.csv` blanks every precision and F1 column of
those rows, as the original threshold-sweep tables and plots do. Counts and recall
are always kept.

**Micro average.** Each scrubber also gets a row with `benchmark = complete_gold`,
shown in the original tables as **Micro avg**. It sums the counts of every
benchmark in the input except SPY and Privasis, then computes micro precision and
strict/relaxed recall from those sums, so large benchmarks dominate. The pool has
no macro scores. If a scrubber lacks one of those benchmarks, its row has no
counts or rates. If the input has only SPY/Privasis benchmarks, no pooled row is
written. Micro F1 for any row (pooled included) is `mask_coverage.f1(precision,
recall)`, where undefined precision counts as 0. Benchmark names outside the
built-in registry count as complete gold. `sweep.csv` has pooled rows at each
threshold.

### Shape

One row **per replaced gold span**, not per full document. Required fields:
`scrubber`, `label`, `surrogate`. Supply only the original evaluator's `placeholder`
and `regenerated` replacements; omit unchanged, deleted, or ambiguous spans.
Original `*.spans.parquet` replacement caches can be used directly.

Optional context: `language`, `region`, `locale`, and `identity` (country-code list,
or a `|`-separated string). Context affects phone and identifier rules. Optional
`profiles` is the list of parsed conditioning-profile dictionaries for that span's
own document, using original field names such as `email`, `first_name`, etc.

Optional **Ground Truth rows** give the reference row of the pooled tables: one row per
gold span of the benchmark documents (all of them, replaced or not, once — not per
system), with the reserved `scrubber: "gold"`, the `label`, and the gold value in
`value` (no `surrogate`). They mirror pii_masker's `replaced_spans.gold_frame`, which
the notebook loads with `replaced_spans.load_gold`. `language`, `region` and `locale`
are read as for replaced spans; `identity` and `profiles` are ignored (the gold frame
has neither). Gold rows keep the shared kind scope (`pii`, or everything under `all`)
rather than a claimed scope. Without gold rows the reference row is omitted.

Outputs: validity categories/reasons, category shares, value-frequency ranks and
concentration, and per-span profile matching when `profiles` are supplied.
Validity and ranks include only the verifiable kinds. Profile matching
also includes other supported kinds. Kind scope defaults to `claimed`.
Gold rows appear in `details`, `outcomes` and `value_ranks` under scrubber `gold`
(their value in the `surrogate` column) and never in the conditioning reports.
`value_ranks` also has one pooled `all` row group per system (every verifiable kind's
values in one counter, pii_masker's `all_kinds_rank_frame`; for `gold`, benchmark by
benchmark, so carry `benchmark` on gold rows to break ties as upstream does). A span
whose `profiles` is an empty list is matched as `unrelated` with no field; only a
missing `profiles` leaves it out of the conditioning reports.

The headline tables of pii_masker's `surrogate_outcomes.build` (ported verbatim):

- `pooled.csv`: one row per system, its replaced spans of every verifiable kind
  pooled (kinds weighted by the system's own span counts): `placeholder`,
  `invalid`, `valid` shares and `n`. Systems in input order, the Ground Truth row
  (`gold`, shown as "Ground Truth" upstream) last.
- `by_kind.csv`: kind x system valid share plus a pooled `all` row; cells under
  50 spans (`MIN_CELL_SPANS`) are empty.

The conditioning tables of pii_masker's `regen_conditioning.build` with
`merge_near_copies=True` (as both shape notebooks call it), per system over its
profile kinds inside the kind scope, from the rows with `profiles`:

- `conditioning_own.csv`: per kind and pooled `all`, the share of spans in
  `exact`, `reformatted` (normalized matches and own-kind near copies),
  `other_field` (other-field matches and near copies), `unrelated`, and `n`.
- `conditioning_summary.csv`: per kind and `all`, `from_profile_own` (exact +
  reformatted), `exact`, `no_field` (the share whose profiles state no field of the
  kind), and `n`.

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
mode, cost frontier/type-recall analyses, LaTeX tables and plots. Shape reports are pooled over the supplied rows; run
separate inputs for separate benchmarks. It does not run the full pipeline from
arbitrary raw corpora.

## Provenance / upstream verification

The code was copied from the standalone package `regen-iclr-eval` v0.2.0 at
`/storage4/scronion/regen_iclr_eval`, with only its `src.` imports rewritten to
`src.edit_regen.iclr_eval.`. The module headers say "Metric subset extracted from
pii_masker; see PROVENANCE.json", but no `PROVENANCE.json` was present in the
upstream package, and its `examples/` directory was empty.

The complete-gold micro average and the incomplete-gold flag in masking were
added after the port. They were taken from pii_masker `refactor-common` (commit
`0cecc09`, 2026-11-06): `SINGLE_PERSON_BENCHMARKS` from `src/benchmarks/registry.py`,
`POOLED_COUNTS`/`POOLED_HEAD` and `_pooled_scores` from
`src/benchmarks/mask_coverage.py`, and `POOLED_BENCHMARK`/`blank_incomplete_gold` and
the pooled rows of `sweep_frame` from `src/benchmarks/mask_coverage_sweep.py`. They
live in `benchmarks/registry.py`, `benchmarks/mask_coverage.py` and
`benchmarks/mask_coverage_sweep.py`. These additions are not covered by the verification below.

Three rule changes pii_masker made after the snapshot (commit `0cecc09`) were then
ported verbatim, so the port scores like pii_masker's current code rather than the
2026-09-25 snapshot:

- **Generic words inside gold** (`mask_coverage.record_counts`, new
  `benchmarks/generic_tokens.py` with `benchmarks/units.py` and
  `random_split/leak_metrics.py`): function words and name particles (lower case
  inside person names) and, inside address parts, street-type words and address
  labels (`Street`, `Rue`, `Apt`, `CEP`, ...) are scored like an ignored region. They
  are no gold token, strict coverage never requires them, and selecting them is
  neither a hit nor a false positive. All masking metrics change; the policy name is
  still `mask_coverage_v1`.
- **IP surrogates** (`structural_checks._ip`): any parseable address of the right
  version is valid; private, loopback and other special-purpose addresses are no
  longer `not_public`/invalid.
- **Profile dates** (`regen_conditioning._same_value`): a DOB surrogate is also read
  without the document's language, so `22. Julio 1959` in a German document is a
  reformatted copy of the profile's date.

Masking and shape numbers therefore no longer reproduce the upstream v0.2.0
verification below.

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
