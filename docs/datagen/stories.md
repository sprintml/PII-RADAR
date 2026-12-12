# Filled stories: contact profiles, story corpora and their control variants

The leakage (`src/edit_regen/leakage/`, "Long Stories (Short)") and extraction (`src/edit_regen/iclr_eval/extraction/`)
evaluations train and attack models on **filled stories**: LLM-written story templates with five PII placeholders
(`[NAME] [EMAIL] [PHONE] [IP] [CREDIT_CARD]`, plus pronoun placeholders) filled from one contact profile each. The code
that builds them was migrated from bartekmarek's `pii_masker` (branch `refactor-common`, commit 0cecc09; the four
control/labeling scripts marked below were untracked files in that checkout and were ported as found on disk on
2026-12-12).

pii_masker, `/storage4/scronion` and multimodal_memorization call Long Stories (Short) `nemotron`, after the
Nemotron-PII values its profiles are built from; their files keep that name (`nemotron_english.*`, `nemotron.json`,
`nemotron/<treatment>/`), and the paths below that point at them are quoted as they are. What this repo writes is named
after the corpus: `long_stories_english.*`. `nemotron_contact_profiles` and `nemotron_profile_pools.json` keep the
name because they are the Nemotron-PII harvest itself.

| here | pii_masker | what it is |
|---|---|---|
| `src/edit_regen/datagen/openpii_corpus/` | `src/openpii_corpus/` (the parts used here) | contact profiles (`contact_profiles`, with one builder per source: `openpii_contact_profiles`, `privasis_contact_profiles`, `nemotron_contact_profiles`, `mockaroo_contact_profiles`), story filling (`story_fill`), ground-truth lookup (`profile_values`), training metadata (`training_metadata`, `rewriter_metadata`), the persona <-> document corpus check (`validate`), and the row parsing and splicing `datagen.templates` builds on (`privasis`, `spans`, `privacy_mask`) |
| `src/edit_regen/datagen/story_eval/canaries.py` | `src/story_eval/canaries.py` | the canary split of a scrubbed story corpus |
| `src/edit_regen/datagen/story_eval/` (`radar_controls`, `replacement_controls`, `random_miss_controls`, `type_confusion`) | the non-CLI part of `scripts/build_story_replacement_controls.py`, `build_story_random_miss_controls.py` and `scrubber_type_confusion.py` | what the control and confusion commands do |
| `src/edit_regen/datagen/commands/` | `scripts/<name>.py` | the CLI steps below |
| `bash_scripts/datagen/stories/` | `slurms/build_nemotron_profiles.sbatch` (adapted) | slurm wrappers |

## Where the evaluation inputs come from

```
all_stories.txt (22,646 unique valid templates; written outside any repo, see "Outside this repo")
  + build_nemotron_contact_profiles (seed 0, n 25,000)  -> pii_masker data/profiles/nemotron_english.{jsonl,json}
                                                           = /storage4/scronion/profiles/nemotron.json   (byte-identical)
  -> fill_stories --unique-templates                    -> pii_masker data/ours/external/nemotron_english.json
                                                           = /storage4/scronion/ours/nemotron_english.json (byte-identical)
  -> pii_masker scripts.run_scrub, one run per scrubber -> data/scrubbed/external/nemotron_english.<scrubber>.jsonl
                                                           = /storage4/scronion/ours/nemotron_english.<scrubber>.jsonl
     (PII-RADAR = ReGen: nemotron_english.regen_new_better.jsonl)
  -> build_story_replacement_controls / build_story_random_miss_controls (from PII-RADAR's file)
                                                        -> data/scrubbed/external/nemotron_english.<tag>.jsonl
  -> multimodal_memorization src/dataset/text_pretrain_*.py
                                                        -> nemotron/<treatment>/text_pretrain_{members,non_members}.json
                                                           (11,323 + 11,323 stories; regen_train: data/leakage/long_stories_short)
```

The two byte-identity checks were made on 2026-12-12 with `cmp`. The member/non-member step lives in
`sprintml/multimodal_memorization` (checkout `/storage1/antoni/multimodal_memorization`, commit 907e814), not in
pii_masker, and is not ported here:

| multimodal_memorization `src/dataset/` | builds |
|---|---|
| `text_pretrain_split_privasis.py` | the seeded (123) member/non-member halves from a filled-story JSON (`scenario0` = the unscrubbed `nemotron_english.json` with `nemotron.json`) |
| `text_pretrain_split_onion.py` | a scrubber's split from its output, membership copied from a reference split |
| `text_pretrain_pii_floor_privasis.py` | the "PII floor": 100 documents per half swapped back to their unscrubbed original (`pii_floor_injected.json`) |
| `text_pretrain_random_privasis.py` | the `random_<scrubber>` controls: each PII type left whole in a random subset of matching size, `[REDACTED_<TYPE>]` elsewhere |
| `text_pretrain_split_regen_jsonl.py` | the `regen_new_better*` splits: scenario0's halves and order, regen_lora_2x's PII floor, `scrubbed_text` elsewhere |

The exact command line that produced each `nemotron/<treatment>/` directory is not recorded there (only the commit
messages of 2026-11 describe the `regen_new_better*` ones).

Control files of this page and the `nemotron/` split each became (matched with `cmp` against
`/storage4/multimodal_memorization/ReGen/iclr_rebuttal/`, the inputs of the `text_pretrain_split_regen_jsonl.py` runs):

| `build_story_replacement_controls --variant` | file tag | multimodal_memorization split |
|---|---|---|
| `faker` | `regen_new_better_faker_values` | `regen_new_better_faker_replace` |
| `mixed_profiles` | `regen_new_better_mixed_profiles` | `regen_new_better_mixed_replace` |
| `consistent_profiles` | `regen_new_better_consistent_profiles` | `regen_new_better_consistent_replace` |
| `faker_profiles` | `regen_new_better_faker_profiles` | probably `regen_new_better_faker_profiles_incons_mail` (no pii_masker copy left to compare) |
| `faker_profiles_work_email` | `regen_new_better_faker_profiles_work_email` | `regen_new_better_faker_profiles_work_email_incons_mail` |
| `faker_profiles_random_work_email` | `regen_new_better_faker_profiles_random_work_email` | `regen_new_better_faker_better_profiles_with_random_company_emails` |
| `presidio_type_errors` | `regen_new_better_presidio_type_errors` | `regen_new_better_presidio_type_errors` |

`build_story_random_miss_controls` writes `radar_miss_rate_{faker_values,mixed_profiles}`. The canary corpus
(`build_story_canaries`) is the `regen_text_canaries` run of the extraction tables (`mockaroo_world.regen_text`).

## Environment

Run everything from the repository root, as `python -m src.edit_regen.datagen.commands.<name>` or
`sbatch bash_scripts/datagen/stories/<name>.bash` (the scripts use `.venv/bin/python`; `PYTHON=` overrides it; logs go
to `outputs/logs/datagen_<name>-<job>.out`, a directory Slurm does not create: `mkdir -p outputs/logs` first). Everything is CPU only. Packages `pyproject.toml` does not list yet: `typer`,
`python-dotenv`, `pandas`, `matplotlib` + `seaborn` (only `scrubber_type_confusion`), `tabulate` (its markdown tables),
and through `synth_profiles.emails` / `pii_quality` the profile pipeline's `tldextract`, `phonenumbers`,
`python-stdnum`, `dateparser`.

Default paths come from `src/edit_regen/datagen/common/paths.py`: `DATA_DIR` is pii_masker's data directory
(`/home/bartekmarek/projects/pii_masker/data` -> `/data3/bartekmarek/pii_masker/data`), read-only for anyone but
bartekmarek. Every command that writes takes an output option; the slurm scripts write under `data/datagen/stories/`
of this repo (git-ignored) and never over the originals. pii_masker's relative `data/...` defaults (the memoized
pools in `data/src/`, `data/privasis`, `data/scrubbed/external`, `data/profiles/nemotron_english.jsonl`,
`data/eval/scrubber_type_confusion`) now resolve against `DATA_DIR`, so they read the same files as before.

## Rebuilding

### Long Stories (Short) (the evaluation corpus)

```bash
sbatch bash_scripts/datagen/stories/build_long_stories.bash          # profiles, validate, fill, cmp vs. scronion
sbatch --export=ALL,REHARVEST=1 bash_scripts/datagen/stories/build_long_stories.bash   # re-read Nemotron-PII/300k
```

which runs

```bash
DATA=/home/bartekmarek/projects/pii_masker/data; OUT=data/datagen/stories
python -m src.edit_regen.datagen.commands.build_nemotron_contact_profiles --seed 0 --n 25000 --out-dir $OUT/profiles
python -m src.edit_regen.datagen.commands.validate contact-profiles $OUT/profiles/long_stories_english.jsonl
python -m src.edit_regen.datagen.commands.fill_stories --stories $DATA/ours/all_stories.txt \
    --profiles $OUT/profiles/long_stories_english.jsonl --output $OUT/ours/long_stories_english.json --unique-templates
```

`--unique-templates` matters: the evaluation corpus has one story per template (22,646 of the 25,000 profiles get
one), so no template is told twice with two identities. Without `REHARVEST` the profile build reads pii_masker's
memoized harvest (`$DATA/src/nemotron_profile_pools.json`); with it, the job reads `nvidia/Nemotron-PII` and
`ai4privacy/pii-masking-300k` from `HF_HOME` (default `/storage3/huggingface`, offline).

### The other story corpora

```bash
sbatch --export=ALL,SOURCE=openpii,GROUP=english bash_scripts/datagen/stories/build_contact_stories.bash
sbatch --export=ALL,SOURCE=privasis,GROUP=english bash_scripts/datagen/stories/build_contact_stories.bash
sbatch --export=ALL,SOURCE=mockaroo bash_scripts/datagen/stories/build_contact_stories.bash   # mockaroo_world
```

These fill all 25,000 profiles, cycling the templates (`{openpii,privasis}_{english,non_english}.json`,
`mockaroo_world.json` in `$DATA/ours/external/`). `openpii`/`privasis` read `$DATA/src/openpii_attributes_by_script_language_label.json`,
the memoized `$DATA/src/openpii_contact_pools.json` and, for privasis, `$DATA/privasis/{english_citizenship,non_english}_60k.json`;
`mockaroo` reads `/storage4/scronion/dataset_training/mockaroo_profiles`.

### Variants of the scrubbed stories

The scrubbed files themselves are scrubber outputs (`pii_masker` `scripts.run_scrub`, and ReGen for PII-RADAR); this
repo does not rebuild them. From them:

```bash
# Replacement and random-miss controls from PII-RADAR's output (all variants; VARIANTS= / MISS_VARIANTS= to choose):
sbatch bash_scripts/datagen/stories/build_story_controls.bash
# one by one:
python -m src.edit_regen.datagen.commands.scrubber_type_confusion --scrubber presidio_t07 --output-dir $OUT/confusion
python -m src.edit_regen.datagen.commands.build_story_replacement_controls --variant presidio_type_errors \
    --out-dir $OUT/scrubbed --confusion-dir $OUT/confusion          # seed 20261106
python -m src.edit_regen.datagen.commands.build_story_random_miss_controls --variant faker --out-dir $OUT/scrubbed   # seed 20261107

# Canaries: stories whose rewrite kept a real value, unscrubbed, and the corpus that plants them back:
python -m src.edit_regen.datagen.commands.build_story_canaries --corpus mockaroo_world --scrubber regen_text \
    --out-dir $OUT/canaries

# [REDACTED_*] / [FP_*] / [UNREDACTED_*] training metadata of maskers, and (user_id, original, output) of rewriters:
python -m src.edit_regen.datagen.commands.build_training_metadata --focus-dir external --out-dir $OUT/training_metadata
python -m src.edit_regen.datagen.commands.build_rewriter_metadata --dataset-dir external --out-dir $OUT/rewriter_metadata

# Which LLM wrote each template (writes all_stories_models.csv):
python -m src.edit_regen.datagen.commands.label_story_models --output $OUT/all_stories_models.csv
```

The controls read PII-RADAR's `$DATA/scrubbed/external/nemotron_english.regen_new_better.jsonl`, write
`long_stories_english.<tag>.jsonl`, look stories up by the profile they were filled from (`--story-profiles`, default
`$DATA/profiles/nemotron_english.jsonl`) and refuse to overwrite an existing output. `presidio_type_errors` needs the
confusion table of `presidio_t07` first, and writes `replacement_counts.csv` beside it. `scrubber_type_confusion` reads
the scrubbed stories from `$DATA/scrubbed/external` (no option).

## Outside this repo

- **The templates, `all_stories.txt`** (75 MB, `$DATA/ours/all_stories.txt` = `/storage4/multimodal_memorization/ReGen/all_stories.txt`):
  written by three LLMs in three blocks, GPT-5.6-luna (stories 0-10,176, asked for 500-700 words), Claude Sonnet 5
  (10,177-20,608, 300-450 words) and Qwen3.5-122B-A10B (20,609-22,645), according to `label_story_models` (the block
  boundaries were checked with a text classifier on 2026-11-06). The generation prompts and code are in neither
  pii_masker nor multimodal_memorization; we did not find them.
- **The scrubber runs** (`pii_masker` `scripts.run_scrub` and `src/pii_detect`, the PII-RADAR / ReGen outputs) and
  the evaluation code that reads the stories (`story_eval.leftovers`, `blind_mia`, `extraction`).
- **The member/non-member splits**: multimodal_memorization `src/dataset/text_pretrain_*.py` (table above).
- **Not ported story builders**: `build_faker_attacker{,_lorem,_privasis}_corpus` (the fair attacker's own corpora;
  they import pii_masker's `extraction` and `blind_mia` attack code), `build_random_split` (random-masking twins of
  the Privasis story sets; needs `random_split.leak_metrics`), `obfuscate_emails` (the `filled_stories_olmo_at*`
  variants), `build_corpus` / `templatize_privasis` (persona <-> document corpora, not stories; their library code,
  `openpii_corpus.{build,pools,personas}`, the refill half of `privasis` and the streaming swap of `synth_swap`, was
  dropped as unused: only `validate corpus` remains, for the corpora already on disk).
- **Unresolved**: `regen_new_better_faker_better_profiles` and `..._with_company_emails`
  (`/storage4/multimodal_memorization/ReGen/iclr_rebuttal/`, 2026-11-10, used by multimodal_memorization splits of the
  same names) match no variant of the ported `build_story_replacement_controls` and no file in pii_masker's data; they
  were presumably made by an earlier, unsaved version of it.
