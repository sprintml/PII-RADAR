# Rebuilding the synthetic profile pools

The 10.67M-row profile pool ReGen samples its profile prefix from (`/storage4/scronion/dataset_training`, v2:
`/storage4/scronion/dataset_training_v2`) was built in bartekmarek's `pii_masker` (branch `refactor-common`). The code
now lives here:

| package / directory | what it is |
|---|---|
| `src/edit_regen/datagen/synth_profiles/` | the generator: resource pack, per-field generators, shard writer, quality filter, Mockaroo enrichment, `generic_id`, training-view export |
| `src/edit_regen/datagen/pii_quality/` | the value grader: every value gets VALID / SUSPECT / INVALID / UNCHECKED (checksums, numbering plans, GeoNames, Luhn, mod-97, PSL, name gazetteers) |
| `src/edit_regen/datagen/commands/` | the CLI steps below, run from the repo root as `python -m src.edit_regen.datagen.commands.<name>` |
| `bash_scripts/datagen/profiles/` | slurm wrappers: graded shards (`pii_quality_shards.sbatch`), the v2 view (`build_profiles_v2.sbatch`), the benchmaxx pool cache (`build_regen_profile_pool.sbatch`) |

What the sets contain, how they were filtered and how well they grade is documented with the data:
`/storage4/scronion/README.md` (v1) and `/storage4/scronion/dataset_training_v2/README.md` (v2). This page only says
how to run the build from this repo.

## Environment

The commands need packages `pyproject.toml` does not list yet: `typer`, `python-stdnum`, `phonenumbers`, `tldextract`,
`dateparser`, `python-dotenv`, `openpyxl` (PESEL / SCB name registers) and `names-dataset` (only for
`fetch_pii_reference_data --what names` and `build_synth_profile_resources`). Everything is CPU only.

`python -m src.edit_regen.datagen.commands.pii_quality validate` stamps the versions of `python-stdnum`, `phonenumbers`,
`tldextract` and `dateparser` into its output: a verdict is reproducible only with the same versions.

## External data

Nothing below is in the repo; the defaults in the code point at these locations.

| what | where | read by |
|---|---|---|
| gazetteers, GeoNames, O*NET, name registers, e-mail reference | `$PII_QUALITY_REFERENCE_DIR`, default `/data2/bartekmarek/PII_screp/reference` (582 MB) | `pii_quality.gazetteers`, `synth_profiles` |
| grader output (`quality/<dataset>/verdicts.shard-*`) | `--out-dir`, default `/data2/bartekmarek/PII_screp` (`common.paths.QUALITY_ROOT`) | `pii_quality`, `filter_synth_profiles` |
| resource pack | `--pack-dir`, default `/data2/bartekmarek/PII_screp/synth_profiles/pack`; the ReGen pack is `/data2/bartekmarek/PII_screp/synth_profiles_regen/pack` | build, e-mail rewrite, verify, Mockaroo enrichment |
| Mockaroo Generate API download (5,480,500 rows, 3.4 GB) | `/storage4/bartekmarek/projects/mockaroo_data_api/data/merged.csv` | `pii_quality validate --dataset mockaroo_profiles`, `export_mockaroo_profiles` |
| the dataset roots each graded set reads | hard-coded per dataset in `pii_quality/datasets.py` (`synth_profiles_10m` → `/data2/bartekmarek/PII_screp/synth_profiles_10m/jsonl`, `synth_profiles_10m_hq` → `/storage4/scronion/dataset_full/profiles/jsonl`, ...) | `pii_quality validate` |

The scronion README writes the staging root as `/storage4/PII_screp/...`. That path does not exist on sprint2 (checked
2026-12-12); the copy that does is `/data2/bartekmarek/PII_screp`, which is also what the code defaults to. The
160-prefix pack of the 10M build (`synth_profiles_10m/pack`) is not in it: rebuild it with step 1 below.

## Prerequisites (built once; ReGen's 5M build of 2026-09-02)

The resource pack and the cleaned Mockaroo export the 10M build starts from:

```
C=src.edit_regen.datagen.commands
STAGE=/data2/bartekmarek/PII_screp/synth_profiles_regen   REGEN=/storage4/multimodal_memorization/ReGen
python -m $C.fetch_pii_reference_data --what names_registry ; python -m $C.fetch_pii_reference_data --what names   # registers, then the gazetteer that includes them (network)
for W in cities postal occupations email_patterns; do python -m $C.fetch_pii_reference_data --what $W; done   # GeoNames, O*NET, PubMed/Debian e-mail shapes
python -m $C.build_synth_profile_resources --out $STAGE/pack --workers 48
python -m $C.pii_quality validate --dataset mockaroo_profiles --num-shards 48 --shard-index N --reference-date 2026-09-02   # N = 0..47
python -m $C.export_mockaroo_profiles --verdicts /data2/bartekmarek/PII_screp/quality/mockaroo_profiles --out $REGEN/mockaroo_profiles
python -m $C.build_phone_prefix_tables --regions-from $REGEN/mockaroo_profiles/manifest.json --base $STAGE/pack/phones.json --out $STAGE/pack/phones_all_regions.json --attempts 80000
```

## v1: `dataset_full` and `dataset_training` (2026-09-03)

The scronion README's "Reproducing" section, in this repo's commands. `N` runs over the shard indices; the graded
steps are what `bash_scripts/datagen/profiles/pii_quality_shards.sbatch` runs as a slurm array.

```
C=src.edit_regen.datagen.commands
PII=/data2/bartekmarek/PII_screp   STAGE=$PII/synth_profiles_10m
FULL=/storage4/scronion/dataset_full   TRAIN=/storage4/scronion/dataset_training
REGIONS="--region BR --region DE --region FR --region IT --region ES --region PL --region SE --region DK --region NL"

# 1. pack with 160 verified phone prefixes per country (64 x 10,000 tails capped a country at 640k records)
cp -r $PII/synth_profiles_regen/pack $STAGE/pack
python -m $C.build_phone_prefix_tables --regions-from /storage4/multimodal_memorization/ReGen/profiles/manifest.json --base $STAGE/pack/phones.v64.json --out $STAGE/pack/phones.json --rebuild-all --prefix-limit 160 --attempts 20000

# 2. build 8M records, settle e-mail contention, self-verify
python -m $C.build_synth_profiles --n-records 8000000 --num-shards 256 --workers 80 --seed 0 --reference-date 2026-09-02 --out-dir $STAGE --pack-dir $STAGE/pack $REGIONS --no-tier-shares
python -m $C.rewrite_profile_emails --root $STAGE --pack $STAGE/pack --write --workers 64
python -m $C.verify_synth_profiles $STAGE --pack-dir $STAGE/pack

# 3. grade every value, keep the fully verified records, re-grade and verify the kept set
python -m $C.pii_quality validate --dataset synth_profiles_10m --num-shards 32 --shard-index N --out-dir $PII --reference-date 2026-09-02   # N = 0..31
python -m $C.pii_quality report --out-dir $PII --dataset synth_profiles_10m
python -m $C.filter_synth_profiles --root $STAGE --verdicts $PII/quality/synth_profiles_10m --out $FULL/profiles --dataset synth_profiles_10m
python -m $C.pii_quality validate --dataset synth_profiles_10m_hq --num-shards 16 --shard-index N --out-dir $PII --reference-date 2026-09-02   # N = 0..15
python -m $C.verify_synth_profiles $FULL/profiles --pack-dir $STAGE/pack

# 4. Mockaroo: copy the cleaned export, re-enrich it against this profiles set, re-grade
cp -r /storage4/multimodal_memorization/ReGen/mockaroo_profiles $FULL/mockaroo_profiles
python -m $C.enrich_mockaroo_profiles --root $FULL/mockaroo_profiles --pack $PII/synth_profiles_regen/pack --phones $PII/synth_profiles_regen/pack/phones_all_regions.json --reference-date 2026-09-02 --seed 0 --avoid $FULL/profiles --reissue-regenerated
python -m $C.pii_quality validate --dataset mockaroo_profiles_10m_hq --num-shards 16 --shard-index N --out-dir $PII --reference-date 2026-09-02   # N = 0..15

# 5. training view (26 columns) and fill reports
for SET in profiles mockaroo_profiles; do
    python -m $C.export_training_profiles --full-root $FULL/$SET --out $TRAIN/$SET
    python -m $C.report_profile_fill --root $TRAIN/$SET --out $TRAIN/$SET/fill_report.md
done
```

Slurm array for a graded step (one task per shard, CPU only):

```
sbatch --array=0-31 --export=ALL,DATASET=synth_profiles_10m,NUM_SHARDS=32,REFERENCE_DATE=2026-09-02 \
    bash_scripts/datagen/profiles/pii_quality_shards.sbatch
```

Note that `pii_quality/datasets.py` fixes where each named dataset is read from (`synth_profiles_10m_hq` reads
`/storage4/scronion/dataset_full/profiles/jsonl`); a rebuild into other roots needs those entries changed first.

## v2: `dataset_full_v2` and `dataset_training_v2` (2026-10-06)

v1's full roots plus a `generic_id` column (unique across both sets), then the 29-column training view (v1's 26 plus
`url`, `iban`, `generic_id`) and its fill reports. v1 is only read.

```
sbatch bash_scripts/datagen/profiles/build_profiles_v2.sbatch
```

which runs

```
python -m src.edit_regen.datagen.commands.add_generic_ids --full-root /storage4/scronion/dataset_full --out-root /storage4/scronion/dataset_full_v2 --workers 8
python -m src.edit_regen.datagen.commands.export_training_profiles --full-root /storage4/scronion/dataset_full_v2/$SET --out /storage4/scronion/dataset_training_v2/$SET --workers 8
python -m src.edit_regen.datagen.commands.report_profile_fill --root /storage4/scronion/dataset_training_v2/$SET --out /storage4/scronion/dataset_training_v2/$SET/fill_report.md
```

for `SET` in `profiles` and `mockaroo_profiles`. The fields the training view keeps are `TRAINING_FIELDS` in
`src/edit_regen/datagen/synth_profiles/training_export.py`.

## The ReGen pool cache over the v2 view (benchmaxx, 27 fields)

The Qwen-tokenized cache ReGen samples from is built by `src/edit_regen/data/profiles/pool.py`. For the 21-field v1
view that is `bash_scripts/regen/precompute_10m_profiles.bash`. For the 27 benchmaxx fields over the v2 view:

```
OUTPUT=data/regen_profile_pools/10M_profiles_rendered_benchmaxx_qwen3_0.6B \
    sbatch bash_scripts/datagen/profiles/build_regen_profile_pool.sbatch
# or directly:
python -m src.edit_regen.datagen.commands.build_regen_profile_pool --output <dir> --workers 32 --verify
```

`--verify` checks that each v2 row's text is the v1 cache's text plus `"; "` and the new fields
(`--reference`, default `/storage4/antoni/regen_train/data/10M_profiles/cache/10M_profiles_rendered_v1_qwen3_0.6B`).
