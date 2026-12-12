# Template datasets: how to rebuild them

The `<TYPE>`-placeholder template datasets under `/storage4/scronion/dataset_templates*` are built by
`src/edit_regen/datagen/templates/` (the producer). Training reads them through `src/edit_regen/data/templates/`
(the consumer, `--templates-root`). The code was migrated from bartekmarek's `pii_masker` (branch `refactor-common`,
commit 0cecc09): `src/templates` became `datagen/templates`, `scripts/<name>.py` became
`datagen/commands/<name>.py` and `slurms/<name>.sbatch` became `bash_scripts/datagen/templates/<name>.bash`. Each
directory's own `README.md` under `/storage4/scronion/` describes its schema, type policy and measured quirks; the
overview is in `/storage4/scronion/README.md` ("Template datasets: which directory is which").

## Before running

- Run everything from the repository root: `python -m src.edit_regen.datagen.commands.<name>`, or
  `sbatch bash_scripts/datagen/templates/<name>.bash` (the scripts `cd` to `$SLURM_SUBMIT_DIR` and refuse any other
  directory). They use `.venv/bin/python`; set `PYTHON=` to use another interpreter. Logs go to
  `outputs/logs/datagen_<name>-<job>.out`.
- The jobs are CPU only (32 cores, 64 GB by default). Builds are resumable per shard: a shard whose `.stats.json`
  exists is skipped, and `--overwrite` (`OVERWRITE=1`) redoes it.
- The build refuses to write into a directory built as another template version. Never rebuild v1 or v2 in place;
  both are still read. Point `OUT_ROOT` / `--out-root` somewhere new to reproduce one.
- Third-party packages beyond regen_train's core dependencies: `typer`, `pandas`, `phonenumbers`, `dateparser` (the
  last three are in the `iclr-eval` extra). `tokenizers` comes with `transformers`.
- `datagen.templates` imports `datagen.synth_profiles.writer`, `datagen.openpii_corpus.{spans,synth_swap,privasis}`
  and `datagen.pii_quality.{taxonomy,checks.contact}`, which are migrated beside it.
- `datagen/benchmarks/` holds only the slice of pii_masker's scrubber benchmark that the templates use:
  `labels.py` and `registry.py` whole, and trimmed copies of `persons.py`, `gold_anchor.py`, `units.py`,
  `structural_checks.py`, `regen_conditioning.py` and `shapes.py` (each docstring says what was kept).

## Inputs read in place

| input | used by |
|---|---|
| Hugging Face cache: `ai4privacy/pii-masking-openpii-1.5m` (`train.jsonl`), `nvidia/Privasis-Zero` (`corpus.parquet`) | `build_templates --source openpii / privasis` |
| `/storage4/bartekmarek/hf_datasets/hub` (`gretelai/synthetic_pii_finance_multilingual`, `beki/privy`) | `build_templates --source gretel_finance / privy` |
| `/storage4/bartekmarek/hf_datasets/privy/train-small.jsonl` (written by `build_templates prepare-privy`) | `build_templates --source privy` |
| `/storage4/multimodal_memorization/regen_model/ReGen/tokenizer.json` | `build_multi_person_templates` (token budget) |
| `/data3/bartekmarek/pii_masker/data/templates/multi_person/` (census, quotas; `--work-dir` moves it) | `build_multi_person_templates` |
| `/data3/bartekmarek/pii_masker/data/{ours/all_stories_models.csv,benchmarks/<name>/documents.jsonl}` | `length_check_templates` |

The paths come from `datagen/common/paths.py` and `datagen/common/hf_data.py`.

## Directory by directory

### `dataset_templates/` (v1, 19 types), 2026-09-10

v1 cannot be rebuilt from this code. The current code always promotes the eight v2 types out of `kept_pii`, and
`--template-version` only switches between the v2 and v3 behavior: no v1 code path is left. v1 stays as built. Its
check still runs:

```bash
python -m src.edit_regen.datagen.commands.check_templates --source openpii --out-root /storage4/scronion/dataset_templates
python -m src.edit_regen.datagen.commands.check_templates --source privasis --out-root /storage4/scronion/dataset_templates
```

### `dataset_templates/multi_person/` (pilot), 2026-10-06

Built from v1. The steps are census, plan, build, the template checker, the contract checks and the report:

```bash
sbatch bash_scripts/datagen/templates/build_multi_person_templates.bash
sbatch --export=ALL,STEPS="plan build check report" bash_scripts/datagen/templates/build_multi_person_templates.bash
sbatch --export=ALL,STEPS=eval-set bash_scripts/datagen/templates/build_multi_person_templates.bash  # validation set
```

`EXTRA="--per-k 1=10000,2=15000,3=15000,4=40000"` changes the quotas of `plan` and `build`.

### `dataset_templates_v2/` (27 types), 2026-10-06

Has the same rows as v1, plus USERNAME, URL, OCCUPATION, EMPLOYER, ORGANIZATION, GENERIC_ID, ACCOUNT_NUMBER and
IBAN as placeholders:

```bash
for SOURCE in openpii privasis; do
  sbatch --export=ALL,SOURCE=$SOURCE,TEMPLATE_VERSION=2,OUT_ROOT=<new root> bash_scripts/datagen/templates/build_templates.bash
done
# v1 -> v2 differences, which must all be allowed promotions:
sbatch --export=ALL,SOURCE=privasis,OLD_ROOT=/storage4/scronion/dataset_templates,NEW_ROOT=<new root> \
    bash_scripts/datagen/templates/compare_template_versions.bash
```

### `dataset_templates_v3/` (27 types, `value_id`), 2026-10-07

This is the default of `build_templates`. Every spelling of a masked number is masked, and every span has a
`value_id`:

```bash
sbatch --export=ALL,SOURCE=openpii  bash_scripts/datagen/templates/build_templates.bash   # build, finalize, check
sbatch --export=ALL,SOURCE=privasis bash_scripts/datagen/templates/build_templates.bash
sbatch --export=ALL,SOURCE=privasis bash_scripts/datagen/templates/compare_template_versions.bash  # v2 -> v3
python -m src.edit_regen.datagen.commands.report_template_value_ids --source privasis   # rows with 2+ values
```

Without SLURM, the same steps are:

```bash
python -m src.edit_regen.datagen.commands.build_templates build --source openpii --num-shards 32 --workers 32
python -m src.edit_regen.datagen.commands.build_templates finalize --source openpii
python -m src.edit_regen.datagen.commands.check_templates --source openpii --out-root /storage4/scronion/dataset_templates_v3
```

### `dataset_templates_benchmaxing/{old_pii,new_pii}/` and `dataset_templates_multiperson/{old_pii,new_pii}/`, 2026-10-10

These are the training variants. `benchmaxing` keeps every row with one profile per document. `multiperson` keeps
the rows that need 2+ profiles and adds order personas. `old_pii` reads v1 and `new_pii` reads v3; `IN_ROOT=`
overrides the input. Each job builds, finalizes and checks every row against its input row:

```bash
for VARIANT in benchmaxing multiperson; do for PII in old_pii new_pii; do for SOURCE in openpii privasis; do
  sbatch --export=ALL,VARIANT=$VARIANT,PII=$PII,SOURCE=$SOURCE bash_scripts/datagen/templates/build_template_variants.bash
done; done; done
```

For a smoke run, set `LIMIT=<rows per shard>`, `SHARDS=<file names>` and `OUT_ROOT=<scratch root>`.

### `dataset_templates_v3_extra/`, `dataset_templates_{benchmaxing,multiperson}_extra/`: Gretel finance and Privy, 2026-10-10

One job per source runs everything: `prepare-privy` (Privy only), the v3 build, the checks, and both variants in
both PII sets. Gretel and Privy have no v1 build, so their `old_pii` sets are made from v3 with the eight newer types
written back. The job sets `HF_HUB_OFFLINE=1`:

```bash
sbatch --export=ALL,SOURCE=gretel_finance bash_scripts/datagen/templates/build_templates_extra.bash
sbatch --export=ALL,SOURCE=privy          bash_scripts/datagen/templates/build_templates_extra.bash
```

### CTC length-check templates (not under `/storage4/scronion`)

`length_check_templates` turns the stories and the benchmark documents into single-shard templates for pii_masker's
CTC length check. It writes to `/data3/bartekmarek/tmp/ctc_length_bias/templates/<dataset>` (`--out-root` changes
it). The decode step (`scripts.ctc_length_bias`) was not migrated.

```bash
python -m src.edit_regen.datagen.commands.length_check_templates --dataset nemotron_test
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
- `datagen/templates/report.py` (per-type counts, cached under `out/templates/`) was used by pii_masker's
  `notebooks/templates_pii_counts.ipynb`. The notebook was not migrated.
