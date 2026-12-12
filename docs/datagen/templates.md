# Template datasets: how to rebuild them

The `<TYPE>`-placeholder template datasets under `/storage4/scronion/dataset_templates*` are built by
`src/datagen/templates/` (the producer: one adapter per source, `export.py` for the sharded build,
`variants.py`, `multi_person/`, and the libraries behind the check and report commands). Training reads them
through `src/edit_regen/data/templates/` (the consumer, `--templates-root`). The code was migrated from
bartekmarek's `pii_masker` (branch `refactor-common`, commit 0cecc09): `src/templates` became `datagen/templates`,
`scripts/<name>.py` became `datagen/commands/<name>.py` and `slurms/<name>.sbatch` became
`bash_scripts/datagen/templates/<name>.bash`. Each directory's own `README.md` under `/storage4/scronion/` describes
its schema, type policy and measured quirks; the overview is in `/storage4/scronion/README.md` ("Template datasets:
which directory is which").

## Before running

- Run everything from the repository root: `python -m src.datagen.commands.<name>`, or
  `sbatch bash_scripts/datagen/templates/<name>.bash` (the scripts `cd` to `$SLURM_SUBMIT_DIR` and refuse any other
  directory). They use `.venv/bin/python`; set `PYTHON=` to use another interpreter. Logs go to
  `outputs/logs/datagen_<name>-<job>.out`; Slurm does not create that directory, so `mkdir -p outputs/logs`
  before the first `sbatch`.
- The jobs are CPU only (32 cores, 64 GB by default). Builds are resumable per shard: a shard whose `.stats.json`
  exists is skipped, and `--overwrite` (`OVERWRITE=1`) redoes it.
- The build refuses to write into a directory built as another template version. Never rebuild v1 or v2 in place;
  both are still read. Point `OUT_ROOT` / `--out-root` somewhere new to reproduce one.
- Third-party packages beyond regen_train's core dependencies: `typer`, `pandas`, `phonenumbers`, `dateparser`, all
  in the `datagen` extra (`uv sync --extra datagen`). `tokenizers` comes with `transformers`.
- `src/datagen` is a package of its own and imports nothing from `src/edit_regen`. The one module both sides read is
  `src/datagen/templates/span_rules.py` (is a DATE a birth date, is a short ADDRESS a bare place name): the
  multi-person build and the training cache build (`src/edit_regen/data/templates/planning.py`) apply the same
  rules. It is standard library only, so training needs no `datagen` extra to import it.
- `datagen.templates` imports `datagen.synth_profiles.writer`, `datagen.openpii_corpus.{spans,privacy_mask,privasis}`
  and `datagen.pii_quality.{taxonomy,checks.contact}`, which are migrated beside it.
- `datagen/benchmarks/` holds only the slice of pii_masker's scrubber benchmark that the templates use:
  `labels.py` and `registry.py` whole, and trimmed copies of `persons.py`, `gold_anchor.py`, `units.py`,
  `structural_checks.py`, `regen_conditioning.py` and `shapes.py` (each docstring says what was kept).

## Inputs read in place

| input | used by |
|---|---|
| Hugging Face cache: `ai4privacy/pii-masking-openpii-1.5m` (`train.jsonl`), `nvidia/Privasis-Zero` (`corpus.parquet`) | `build_templates --source openpii / privasis` (`build_templates_radar.bash`) |
| `/storage4/bartekmarek/hf_datasets/hub` (`gretelai/synthetic_pii_finance_multilingual`, `beki/privy`) | `build_templates --source gretel_finance / privy` |
| `/storage4/bartekmarek/hf_datasets/privy/train-small.jsonl` (written by `build_templates prepare-privy`) | `build_templates --source privy` |
| `/storage4/multimodal_memorization/regen_model/ReGen/tokenizer.json` | `build_multi_person_templates` (token budget) |
| `/data3/bartekmarek/pii_masker/data/templates/multi_person/` (census, quotas; `--work-dir` moves it) | `build_multi_person_templates` |
| `/data3/bartekmarek/pii_masker/data/{ours/all_stories_models.csv,benchmarks/<name>/documents.jsonl}` | `length_check_templates` |

The paths come from `datagen/common/paths.py` and `datagen/common/hf_data.py`.

## Directory by directory

Two scripts cover the datasets training reads: `build_templates_radar.bash` (v1, the single-person templates of
`regen_new_better`) and `build_templates_multipersonal.bash` (`multiperson/old_pii`, the templates of
`preset=multiperson`). Every other directory below is rebuilt with its `python -m` commands.

### `dataset_templates/` (v1, 19 types), 2026-09-10

The templates `regen_new_better` trains on (`TEMPLATES_ROOT`, the default of `precompute_template_profiles`).
`--template-version 1` rebuilds them: OpenPII keeps the labels behind the eight v2 types verbatim in `kept_pii`, and
Privasis renders its kept values as found instead of promoting them. Only OpenPII and Privasis have a v1 build. The
script builds both sources into a new root (it refuses the shipped one), then finalizes and checks each:

```bash
sbatch --export=ALL,OUT_ROOT=/storage4/scronion/dataset_templates_v1_rebuild \
    bash_scripts/datagen/templates/build_templates_radar.bash
python -m src.datagen.commands.check_templates --source openpii --out-root /storage4/scronion/dataset_templates
```

The shipped build ran from uncommitted pii_masker code at `aa311e2`; the first commit holding it is `aa103ed`
(2026-09-13), which the v1 mode follows. A smoke rebuild of shards 0 and 17 (3,000 rows each, both sources) matched
the shipped shards row for row, schema included, 2026-12-12.

### `dataset_templates/multi_person/` (pilot), 2026-10-06

Built from v1; nothing trains on it. The steps are census, plan, build, the template checker, the contract checks and
the report, each a subcommand of `build_multi_person_templates` (`--per-k 1=10000,2=15000,3=15000,4=40000` changes
the quotas of `plan` and `build`; `eval-set` writes the validation set):

```bash
M=src.datagen.commands.build_multi_person_templates
python -m $M census --workers 32 && python -m $M plan
python -m $M build --workers 32 --out-root /storage4/scronion/dataset_templates --overwrite
python -m src.datagen.commands.check_templates --source multi_person --out-root /storage4/scronion/dataset_templates
python -m $M check --workers 8 --out-root /storage4/scronion/dataset_templates
python -m $M report --out-root /storage4/scronion/dataset_templates
```

### `dataset_templates_v2/` (27 types), 2026-10-06

Has the same rows as v1, plus USERNAME, URL, OCCUPATION, EMPLOYER, ORGANIZATION, GENERIC_ID, ACCOUNT_NUMBER and
IBAN as placeholders. `compare_template_versions` checks that every v1 -> v2 difference is an allowed promotion:

```bash
python -m src.datagen.commands.build_templates build --source openpii --template-version 2 \
    --out-root <new root> --num-shards 32 --workers 32
python -m src.datagen.commands.build_templates finalize --source openpii --out-root <new root>
python -m src.datagen.commands.compare_template_versions --source openpii \
    --old-root /storage4/scronion/dataset_templates --new-root <new root>
```

### `dataset_templates_v3/` (27 types, `value_id`), 2026-10-07

This is the default of `build_templates`. Every spelling of a masked number is masked, and every span has a
`value_id`. `new_pii` reads it:

```bash
python -m src.datagen.commands.build_templates build --source openpii --num-shards 32 --workers 32
python -m src.datagen.commands.build_templates finalize --source openpii
python -m src.datagen.commands.check_templates --source openpii --out-root /storage4/scronion/dataset_templates_v3
python -m src.datagen.commands.compare_template_versions --source privasis   # v2 -> v3
python -m src.datagen.commands.report_template_value_ids --source privasis   # rows with 2+ values
```

### `dataset_templates_multiperson/{old_pii,new_pii}/`, 2026-10-10

The training variant: `multiperson` keeps the rows that need 2+ profiles and adds order personas. `old_pii` reads
v1 and is what `preset=multiperson` trains on; the script builds, finalizes and checks every row against its input row
for both sources (`SOURCES=` narrows it, `IN_ROOT=` reads another v1 build such as the radar rebuild):

```bash
sbatch bash_scripts/datagen/templates/build_templates_multipersonal.bash
```

For a smoke run, set `LIMIT=<rows per shard>`, `SHARDS=<file names>` and `OUT_ROOT=<scratch root>`. `new_pii` reads
v3 and has no script: run `build_template_variants {build,finalize,check} --variant multiperson --pii new_pii
--source <source>`.

### `dataset_templates_v3_extra/`, `dataset_templates_multiperson_extra/`: Gretel finance and Privy, 2026-10-10

Nothing trains on these. Per source: `build_templates prepare-privy` (Privy only), then `build_templates
build/finalize` and `check_templates` with `--out-root /storage4/scronion/dataset_templates_v3_extra`, then
`build_template_variants build/finalize/check --variant multiperson` in both PII sets with `--in-root` at that root
and `--out-root /storage4/scronion/dataset_templates_multiperson_extra`. Gretel and Privy have no v1 build, so their
`old_pii` sets are made from v3 with the eight newer types written back. Set `HF_HUB_OFFLINE=1`; both snapshots sit in
their own cache.

### CTC length-check templates (not under `/storage4/scronion`)

`length_check_templates` turns the stories and the benchmark documents into single-shard templates for pii_masker's
CTC length check. It writes to `/data3/bartekmarek/tmp/ctc_length_bias/templates/<dataset>` (`--out-root` changes
it). The decode step (`scripts.ctc_length_bias`) was not migrated.

```bash
python -m src.datagen.commands.length_check_templates --dataset nemotron_test
```

### ai4privacy (`data/sources/dataset_templates/ai4privacy`)

This one was never pii_masker code. regen_train built it with its own
`src/edit_regen/data/commands/templatize_ai4privacy.py` and `bash_scripts/regen/templatize_ai4privacy.bash`, added in
4b2912b and deleted in ab7c275, when the corpus was dropped from training. To rebuild it, restore those files from
4b2912b with `git show 4b2912b:<path>`. `data/sources/dataset_templates/{openpii,privasis}` are symlinks to v1.

## Notes

- `manifest.json` records the `git rev-parse HEAD` of the directory the build runs in, which is now regen_train's.
- The Privasis manifest's normalization note still reads `src.common.value_patterns.normalize_text`, as in the
  existing builds. It is a manifest string, not an import, and was left unchanged so that rebuilt manifests match.
- pii_masker's `templates/report.py` (per-type counts for its `notebooks/templates_pii_counts.ipynb`) was dropped
  with the notebook, which was not migrated.
