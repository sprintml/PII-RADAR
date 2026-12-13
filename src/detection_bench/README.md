# Detection benchmark (the paper's PII-detection tables)

The scrubber benchmark behind the paper's PII-detection tables. Seven public benchmarks are exported into one
record schema with their gold spans; PII-RADAR and seven baseline scrubbers run over them through one command
(`run_scrub`); every output is scored at span and token level (recall, precision, F1) against the gold, timed for
throughput and GPU-hours, and, for the rewriters, checked for the shape of the values they put in place of the PII.
PII-RADAR itself is trained and exported by `src/radar` (see the [developer guide](../README.md)); this package
consumes its exports from `outputs/hub/`.

Every command below runs from the repository root, and every path in code font is relative to it. The Slurm
launchers are in `bash_scripts/detection_bench/`.

| Benchmark | Source | Directory |
|---|---|---|
| Nemotron-PII, test | `nvidia/Nemotron-PII` | `nemotron_test` |
| Privasis-Zero, hard / vanilla (test) | `nvidia/Privasis-Zero` | `privasis_zero_hard`, `privasis_zero_vanilla` |
| pii-masking-300k, validation | `ai4privacy/pii-masking-300k` | `pii_masking_300k_validation` |
| SPY, legal / medical | `mks-logic/SPY` | `spy_legal`, `spy_medical` |
| REDACT (all 25 languages) | `guneeshvats/REDACT-PII-Benchmark` | `redact_full` |

`finer_test` (`nlpaueb/finer-139`) is exported with the others but not evaluated. SPY and Privasis-Zero annotate
one person per document, so their precision and F1 measure the gold's scope rather than the system: the notebook
prints those cells grey and keeps them out of the pooled column over the complete-gold benchmarks (Nemotron, 300k,
REDACT).

The baselines are Presidio (`presidio`, `presidio_t07` at score threshold 0.7), Piiranha (`piiranha`), the OpenAI
Privacy Filter (`privacy_filter`, through the `opf` package), OpenPipe (`openpipe`; `openpipe_radar` is its
replace mode), Privasis Cleaner 0.6B and 4B (`privasis_cleaner[_4b][_replace]`), the eternisai Anonymizer 0.6B /
1.7B / 4B (`anonymizer_*`), and zero-shot prompted LLMs (`gemma4_e4b` on vLLM, `qwen38_27b` through the Blablador
API, each with a `_replace` rewriter twin). `pplx` (Perplexity PII masking), `scrubadub` and `shinrai_pii` are
registered as well. PII-RADAR runs as detector `radar`: `--mode radar` (default) rewrites the flagged spans against a
sampled surrogate profile and records the replacements in `radar_replacements`, `--mode redact` masks them as
`[MASKED_PII]`; both record the copy gate in `radar_copy_probabilities`, so the copy threshold can be swept after the
run. The paper's row is tag `pii_radar`. Which knobs a detector takes is declared on its `DetectorSpec` in
`pii_detect/registry.py`; the display names live in `common/plot_utils.FANCY_NAMES`, the tag families in
`common/scrubber_names.py`.

## Layout

| Sub-package | What it owns |
|---|---|
| `common/` | Primitives every other sub-package shares: the repository-relative data and output roots (`paths.py`), the label taxonomy, value regexes, text folding and search, hashing, JSONL I/O, country codes, scrubber names, plot styling. |
| `pii_detect/` | The scrubbers: `LabelMappedDetector` for span detectors, `GenerativeScrubber` for rewriting LLMs (vLLM when importable, else `transformers`), the PII-RADAR wrapper (`radar.py`, with packing, profile filtering and quantization), a typed registry, optional per-run telemetry (`metering.py`). |
| `benchmarks/` | The benchmark export and registry, gold-label normalization, the span-level evaluation and its caches, source selections at character / token / span level, the copy-threshold sweep and calibration, the rewriter evaluation (replaced spans, replacement shape, validity, variety, value ranks), and the PII-RADAR ablation, checkpoint and provenance analyses. |
| `scrub_cost/` | What a scrub run costs: slurm-log parsing into per-run wall time, throughput and GPU-hours, pooling across benchmarks, and the transformers-versus-vLLM engine comparison. |
| `blind_mia/` | The blind membership-inference attack on scrubber residue (features, attack) and the per-slot outcomes and surrogate profiles of replace-style scrubbers that it reads. |
| `random_split/` | Random-masking controls and the leak metrics shared with the evaluation notebooks. |
| `faker_radar/` | Faker surrogates applied after the fact to a masker's `[MASKED_*]` output, so every masker gets a replace-style twin without re-running it. |
| `pii_quality/` | Value-validity grading of PII annotations: the kind taxonomy, the per-kind checks, region resolution, e-mail patterns, gazetteers, and the dataset adapters the benchmark export reads (Nemotron, Privasis-Zero, the pii-masking-300k reader, SPY, REDACT, FiNER, ...). |
| `openpii_corpus/` | The profile values, training-metadata conversion, story-fill table and build helpers the evaluation and the export use. |
| `synth_profiles/` | `rng.py`, the deterministic index permutation and seed derivation. |
| `commands/` | The command-line entry points, run as `python -m src.detection_bench.commands.<name>`. A leading underscore marks a notebook builder (`_build_*_nb`), which writes a notebook under `notebooks/`. |

`resources/` holds the data tables the modules read (`countries.json`). The package is self-contained: the only
import from outside it is `src.radar.hub.releases`, the registry of PII-RADAR builds. Tests are in
`tests/detection_bench/`.

Everything the benchmark reads and writes sits under three roots:

```
data/detection_bench/                       inputs and caches (common/paths.DATA_DIR)
  benchmarks/<benchmark>/documents.jsonl    the exported benchmarks with their gold spans
  scrubbed/<benchmark>/documents.<tag>.jsonl
                                            one scrubber output per tag; shards/ and staging/ hold unfinished parts
  eval/benchmarks/                          span-eval caches, selection/, replaced_spans/, precision_diagnosis/,
                                            copy-threshold sweeps
  eval/benchmark_populations/               the blind-MIA span populations (parquet)
  llm_cache/                                the Blablador answers, so a resubmitted run resumes
outputs/detection_bench/                    tables, figures and run outputs (common/paths.OUTPUTS_DIR)
  scrub_metrics/                            per-run --metrics-csv telemetry
  scrub_cost/                               runs.csv, summary.csv, metrics.csv, engine_comparison.csv
  cost_comparison.tex                       the cost table
  cost_frontier_own_evidence_0.95/          the cost frontier of notebooks/benchmark_eval.ipynb (figure input)
  surrogate_outcomes/, value_ranks_verifiable/
                                            replacement shape of notebooks/benchmark_shape_eval.ipynb (figure input)
  selection_eval/, strict_eval/, value_ranks/, ablations/
outputs/logs/detection_bench/scrub/         the Slurm logs, which the cost report parses
```

## Setup

```bash
uv sync --frozen --extra detection-bench
source .venv/bin/activate
python -m spacy download en_core_web_lg                     # the spaCy model Presidio loads
bash bash_scripts/detection_bench/setup_vllm_venv.sh        # .venv-vllm: vLLM 0.19.1 for the generative scrubbers
```

The `detection-bench` extra is self-contained: it adds every package the scrubbers and the evaluation need to the
project environment and pulls in no other extra. It has one build prerequisite. The token-level scores use ICU word
segmentation, and the scorer refuses anything but PyICU 2.16.2 built against ICU 73.1. PyICU builds from source, so
the ICU 73.1 headers and libraries must be visible to `pkg-config` when the extra is installed, for example:

```bash
PKG_CONFIG_PATH=<icu-73.1-prefix>/lib/pkgconfig LD_LIBRARY_PATH=<icu-73.1-prefix>/lib \
    uv sync --frozen --extra detection-bench
```

An rpath to `<icu-73.1-prefix>/lib` works in place of `LD_LIBRARY_PATH`, which otherwise has to be set at run time as
well. vLLM is not part of the project environment: `setup_vllm_venv.sh` builds a second interpreter at
`.venv-vllm/`, and the launchers of the Anonymizer, OpenPipe, Privasis Cleaner 4B, Gemma and OPF Triton runs use it
(`PYTHON_BIN` or `VLLM_PYTHON_BIN` points them elsewhere). The Blablador runs need `BLABLADOR_API_KEY`.

Models and datasets are read from the Hugging Face cache, at Hugging Face's standard location unless `HF_HOME` says
otherwise; a shared model cache is set through `HF_HOME` in the repository's `.env` or in the environment. The
launchers run with `HF_HUB_OFFLINE=1`, so every checkpoint must be in that cache before a job starts. PII-RADAR's
export ships its own model code, which `transformers` copies under `HF_MODULES_CACHE` (by default inside `HF_HOME`):
when `HF_HOME` is a read-only shared cache, point `HF_MODULES_CACHE` at a writable directory.

Submit every launcher from the repository root. Slurm does not create the log directory: the `submit_*.sh` scripts
and most jobs create `outputs/logs/detection_bench/scrub/`, so run `mkdir -p outputs/logs/detection_bench/scrub`
before the first direct `sbatch`.

## Running the benchmark

**Reproducing the paper's tables.** The detection tables (Tables 2, 7 and 8: recall, precision, F1 per benchmark
and the Average columns) are `notebooks/benchmark_eval.ipynb` as its builder writes it: PII-RADAR at copy threshold
0.95, each system on its own evidence, on the categories it claims, generic words counted (`count`). It exports them
to `outputs/detection_bench/benchmark_masking_metrics_own_evidence_0.95.csv`. The ablation table is
`notebooks/benchmark_eval_ablations.ipynb` as built (copy threshold 0.9, generic words ignored), exported to
`outputs/detection_bench/benchmark_masking_metrics_radar_abl_own_evidence_0.9.csv`. The steps below produce their
inputs.

Scored on the scrubber outputs they were computed from, these notebooks reproduce the published tables exactly.
Scrubbing again in another software environment moves a small share of borderline decisions. On a 64-document
SPY-legal sample, Presidio (score threshold 0.7) and Piiranha reproduced their saved outputs exactly (64 of 64
documents), the OpenAI Privacy Filter matched on 63 of 64 documents and OpenPipe on 31 of 32. A fresh PII-RADAR
export sampled the same conditioning profile for every document and gave the same gate decision at threshold 0.95 on
99.8% of the stored tokens (11 of 5,525 differed), and the fresh and the original export gave identical outputs, so
the difference comes from the software environment (the PyTorch version), not the export. Freshly scrubbed numbers may
therefore differ slightly from the published ones.

### 1. Export the benchmarks

```bash
python -m src.detection_bench.commands.build_benchmark --name all
python -m src.detection_bench.commands.build_benchmark --name nemotron_test --limit 200 --out-dir /tmp/nemotron_smoke
```

Each benchmark lands in `data/detection_bench/benchmarks/<name>/documents.jsonl` (`sample_id`, `text`, `spans`,
`ignore_spans`, ...), so `run_scrub --keep-all` carries the gold through to the scrubbed file.

### 2. Export PII-RADAR

```bash
bash bash_scripts/cache/precompute_10m_profiles.bash --workers <n>    # the 10M pool cache, built once
python -m src.radar.hub.export --revision pii_radar --device cuda:0    # -> outputs/hub/PII-RADAR-pii_radar
```

The export samples its conditioning profiles from the 10M pool cache, which must exist first. The precompute script,
described in the [developer guide](../README.md), reads the profile parquet under `data/datasets/dataset_training`
and the pinned GeoNames snapshot under `data/sources/gazetteer`. `run_scrub --radar-profile-pool <dir>` points a run
at another pool cache. `python -m src.radar.hub.releases` lists the registered revisions. `RADAR_MODEL_DIR`, `run_scrub --model` or a bare
revision name points the scrubber at another export.

### 3. Scrub the benchmarks

One run of one scrubber over one file:

```bash
python -m src.detection_bench.commands.run_scrub \
    --input data/detection_bench/benchmarks/spy_legal/documents.jsonl \
    --detector presidio --device cpu --batch-size 16 --keep-all \
    --output data/detection_bench/scrubbed/spy_legal/documents.presidio.jsonl
```

The `text` column is scrubbed into `scrubbed_text`; scrubbers that report side columns add them. `--metrics-csv`
appends one row of wall / CPU / GPU telemetry, `--num-shards` / `--shard-index` cut the input contiguously, and
`--limit` takes a prefix for a smoke run.

The full sweep is a set of Slurm arrays, each skipping an output that already exists:

```bash
# presidio, presidio_t07, scrubadub (CPU); privacy_filter, privasis_cleaner, openpipe; piiranha; pplx;
# anonymizer_{0_6b,1_7b,4b}; openpipe_radar; radar (outputs/hub/PII-RADAR).
bash bash_scripts/detection_bench/submit_benchmarks.sh

sbatch bash_scripts/detection_bench/run_scrub_benchmarks_privasis_replace.sbatch   # privasis_cleaner_replace
sbatch bash_scripts/detection_bench/run_scrub_privasis_4b.sbatch                   # privasis_cleaner_4b_replace, sharded
sbatch bash_scripts/detection_bench/run_scrub_benchmarks_gemma4.sbatch             # gemma4_e4b, sharded
sbatch --array=0-15%1 --export=ALL,DETECTOR=qwen38_27b \
    bash_scripts/detection_bench/run_scrub_benchmarks_blablador.sbatch            # qwen38_27b, into staging/
sbatch bash_scripts/detection_bench/run_scrub_benchmarks_radar_redact.sbatch       # radar_redact (gate-only export)
sbatch bash_scripts/detection_bench/run_scrub_benchmarks_radar_text.sbatch         # radar_text

# PII-RADAR as the paper reports it: a smoke test of the export, then one short task per benchmark (tag pii_radar).
REVISION=pii_radar bash bash_scripts/detection_bench/submit_radar_revision.sh
```

`submit_radar_revision.sh` takes any registered revision. The tag defaults to `radar_<REVISION>`, except that
revision `pii_radar` is scored as `pii_radar` and revision `multiperson` as `pii_radar_multipersonal`: those are the
tags the scorer, the notebooks and the figures expect, so the command above writes
`data/detection_bench/scrubbed/<benchmark>/documents.pii_radar.jsonl`. `TAG=` overrides the default, and a run with
`PROFILE_POOL` or `QUANTIZATION` needs a tag of its own. The ablation and checkpoint studies run the same way:

```bash
python -m src.detection_bench.commands._build_benchmark_eval_ablations_nb   # notebooks/benchmark_eval_ablations.ipynb
bash bash_scripts/detection_bench/submit_radar_ablations.sh          # radar_abl_<variant>, then warm + that notebook
sbatch bash_scripts/detection_bench/run_radar_checkpoints.sbatch     # radar_ckpts_<step>, revision radar_ckpts
```

The ablation builder reads its tables at copy threshold 0.9 by default, as the paper's ablation table does, and
writes `notebooks/benchmark_eval_ablations.ipynb`; another threshold gets its own file (`--copy-threshold 0.95`
writes `notebooks/benchmark_eval_ablations_0.95.ipynb`), and an executed notebook is replaced only with `--force`.
`submit_radar_ablations.sh` warms the ablation tags' caches with `BENCHMARK_EVAL_GENERIC_WORDS=ignore`, and the
checkpoint caches are warmed and read the same way (see `run_radar_checkpoints.sbatch` and
`radar_checkpoint_curve`).

### 4. Merge and post-process

```bash
sbatch --dependency=afterok:<array> bash_scripts/detection_bench/merge_privasis_4b_shards.sbatch
sbatch --export=ALL,TAG=gemma4_e4b,MERGE=1,TWIN=1 bash_scripts/detection_bench/finish_prompted_llm.sbatch
sbatch --export=ALL,TAG=qwen38_27b,PROMOTE=1,TWIN=1 bash_scripts/detection_bench/finish_prompted_llm.sbatch
SCRUBBER=pii_radar sbatch bash_scripts/detection_bench/postprocess_benchmarks_radar.sbatch
```

`finish_prompted_llm.sbatch` joins sharded outputs (`MERGE=1`), moves a complete set of API outputs out of
`staging/` (`PROMOTE=1`) and derives the `<tag>_replace` rewriter twin (`TWIN=1`,
`commands/derive_llm_surrogates.py`). `postprocess_benchmarks_radar.sbatch` extracts the blind-MIA populations,
warms the eval caches, sweeps the copy threshold over the recorded gate and refreshes the cost report for one
PII-RADAR tag. Rewriters are evaluated as maskers over the regions they edited; the conversion runs in memory during
the evaluation, and `mask_rewriter_edits.sbatch` (`commands/mask_rewriter_edits.py`) writes the masked twin to disk
only when one is wanted as a file.

### 5. Warm and run the evaluation

```bash
sbatch bash_scripts/detection_bench/warm_benchmark_eval.sbatch           # SCRUBBERS="pii_radar pplx" limits the tags
python -m src.detection_bench.commands._build_benchmark_eval_nb          # writes notebooks/benchmark_eval.ipynb
sbatch --dependency=afterok:<warm> bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch

# Headless scoring at the notebook's copy threshold, each scrubber on the types it supports (--all-pii-types
# scores every surviving gold type instead). Tables in outputs/detection_bench/selection_eval/.
python -m src.detection_bench.commands.eval_selection --mode selection --scoring-policy mask_coverage \
    --copy-threshold 0.95 --workers 4
```

The warm job re-scores every scrubbed file whose eval cache is stale and refreshes the stranger-null calibration.
The builders generate the notebooks that produced the paper's tables. `notebooks/benchmark_eval.ipynb` scores
source selections at character, token and span level with precision, recall and F1; it reads PII-RADAR's copy gate
at threshold 0.95 (`RADAR_COPY_THRESHOLD`), scores each system on its own evidence (`SHARED_POPULATION`, exports
suffixed `_own_evidence_0.95`) and on the categories the system claims (`KIND_SCOPE = 'claimed'`). Gold comes only
from the benchmarks' own annotations. The notebook runner takes `NOTEBOOK=` for the other generated notebooks
(`notebooks/benchmark_eval_ablations.ipynb`, `notebooks/masking_precision_diagnosis.ipynb` from
`_build_masking_precision_nb`) and `CELLS=<id prefix>` to re-execute one section.

Generic words inside gold (the `Street` of an address, the `de la` of a name) are scored under one of two
policies, set by `BENCHMARK_EVAL_GENERIC_WORDS` (`benchmarks/generic_tokens.py`). With `count`, the default, every gold
word is a gold unit: this reproduces the paper's detection tables (Tables 2, 7 and 8), the copy-threshold sweep and
the cost frontier. With `ignore`, generic words inside gold are scored like an ignored region: this is the rule of the
ablation and checkpoint tables. The policy is part of the cache identity, so the two never share a cache. Each
notebook sets its own policy in its config cell (`benchmark_eval.ipynb` and `masking_precision_diagnosis.ipynb`:
`count`; `benchmark_eval_ablations.ipynb`: `ignore`). The headless commands (`eval_selection`,
`sweep_copy_thresholds`, `warm_benchmark_eval`, `radar_checkpoint_curve`, ...) and the launchers that run them follow
the environment variable and default to `count`.

Replacement shape and the rewriter tables:

```bash
sbatch bash_scripts/detection_bench/extract_replaced_spans.sbatch       # data/detection_bench/eval/benchmarks/replaced_spans/
python -m src.detection_bench.commands._build_benchmark_shape_eval_nb   # writes notebooks/benchmark_shape_eval.ipynb
sbatch bash_scripts/detection_bench/run_benchmark_shape_eval_nb.sbatch
sbatch bash_scripts/detection_bench/plot_surrogate_outcomes.sbatch      # outputs/detection_bench/surrogate_outcomes/
sbatch bash_scripts/detection_bench/plot_value_ranks.sbatch             # outputs/detection_bench/value_ranks/
python -m src.detection_bench.commands._build_multi_person_replacement_nb
sbatch bash_scripts/detection_bench/run_multi_person_replacement_nb.sbatch
```

### Paper figures

The benchmark's two figures are drawn by `python -m src.radar.visualization` from
`config/visualization/panels/benchmark.yaml`, out of three CSVs the notebooks export:

| Frame | Written by |
|---|---|
| `outputs/detection_bench/cost_frontier_own_evidence_0.95/cost_frontier_points.csv` | `notebooks/benchmark_eval.ipynb` (after `scrub_cost_report`) |
| `outputs/detection_bench/surrogate_outcomes/replacement_outcomes_pooled.csv` | `notebooks/benchmark_shape_eval.ipynb` |
| `outputs/detection_bench/value_ranks_verifiable/value_ranks.csv` | `notebooks/benchmark_shape_eval.ipynb` |

The figure code reads copies under `outputs/plot_data/benchmark/` with the same relative paths, so the three
directories are copied or linked there:

```bash
mkdir -p outputs/plot_data/benchmark
for d in cost_frontier_own_evidence_0.95 surrogate_outcomes value_ranks_verifiable; do
    ln -sfn "../../detection_bench/$d" "outputs/plot_data/benchmark/$d"
done
python -m src.radar.visualization --visual benchmark_cost_frontier benchmark_replacement_shape
```

### 6. Sweep the copy threshold

```bash
sbatch bash_scripts/detection_bench/sweep_copy_thresholds.sbatch        # SCRUBBERS="pii_radar" limits the tags
python -m src.detection_bench.commands.sweep_copy_thresholds --scrubber pii_radar --family benchmark --workers 4
```

Every PII-RADAR output stores its gate's P(copy) per token, so the sweep re-applies other thresholds without the
model and caches the result beside the eval caches; the notebook reads PII-RADAR's masking at copy threshold 0.95.
`diagnose_masking_precision.sbatch` traces where that precision goes.

### 7. What a scrub run costs

```bash
python -m src.detection_bench.commands.scrub_cost_report                  # -> outputs/detection_bench/scrub_cost/
python -m src.detection_bench.commands.scrub_cost_report --by-cache-key   # split a detector by the model it ran
python -m src.detection_bench.commands.cost_comparison_table              # -> outputs/detection_bench/cost_comparison.tex
python -m src.detection_bench.commands.cost_engine_comparison             # transformers versus vLLM
python -m src.detection_bench.commands.cost_backend_tables                # the table in both engine variants
```

Two sources feed the report. Every past run is reconstructed from its log in
`outputs/logs/detection_bench/scrub/`: the header lines and the tqdm bar carry detector, input, rows and elapsed
time, so `runs.csv` (per run) and `summary.csv` (per detector and device) need nothing re-run. The bar times the
scrub loop only; model load and the write are outside it. `--metrics-csv` measures a live run instead (wall, CPU,
NVML utilization and memory): the GPU launchers write one file per array task under
`outputs/detection_bench/scrub_metrics/` (`SCRUB_METRICS_DIR` moves it), which the report merges into
`metrics.csv`. The CPU launchers cannot, because they fan out over `--num-proc` workers, so their cost comes from the
logs. GPU-hours count one card per run.

The cost table compares the systems under one protocol, so some rows are re-timed one process per A40 into
throwaway trees under `data/detection_bench/scrubbed/`: `time_cost_comparison.sbatch` (`_cost_timing/`),
`time_cost_anonymizer_transformers.sbatch` (`_cost_timing_transformers/`) and `time_cost_engine_matched.sbatch`
(`_cost_timing_matched_<engine>/`); `scrub_cost/pooling.py` decides which measurement each row reports.
`measure_gpu_cost.sbatch` probes peak memory and utilization, and `check_opf_batching.sbatch` and
`profile_radar_speedups.sbatch` time OPF's batching and PII-RADAR's padded and packed paths.

## Tests

```bash
pytest tests/detection_bench
```

The directory skips itself when the `detection-bench` extra is not installed.
