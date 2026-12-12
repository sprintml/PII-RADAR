"""Repo-relative data locations and the one file-name rule every reader of `data/scrubbed` shares."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

DATA_DIR = Path("/home/bartekmarek/projects/pii_masker/data")
PROFILES_DIR = DATA_DIR / "profiles"
CORPORA_DIR = DATA_DIR / "corpora"
BENCHMARKS_DIR = DATA_DIR / "benchmarks"
PRIVASIS_DIR = DATA_DIR / "privasis"
SCRUBBED_DIR = DATA_DIR / "scrubbed"
EVAL_DIR = DATA_DIR / "eval"
BENCHMARK_EVAL_DIR = EVAL_DIR / "benchmarks"
BENCHMARK_POPULATIONS_DIR = EVAL_DIR / "benchmark_populations"
BENCHMARK_CALIBRATION_DIR = EVAL_DIR / "benchmark_calibration"
EXTRACTION_EVAL_DIR = EVAL_DIR / "extraction"
TRAINING_METADATA_DIR = DATA_DIR / "training_metadata"
# Membership-inference sets: benchmark documents as masked template + profile per system (`src/mia_data/`).
MIA_DATA_DIR = DATA_DIR / "mia"
CANARIES_DIR = DATA_DIR / "canaries"
QUALITY_ROOT = Path("/data2/bartekmarek/PII_screp")
# Prefix-continuation extraction outputs rsynced from the cluster, one directory per attacked model.
ONION_EXTRACTION_DIR = Path("out") / "onion_scrub" / "extraction"
# The same attack on the models trained on the Mockaroo-filled story corpus, with one extract file per checkpoint epoch.
MOCKAROO_EXTRACTION_DIR = Path("out") / "mockaroo"
# The second Mockaroo-corpus training run (CISPA cluster): one checkpoint, member + non-member + scrubbed-document prompts.
CISPA_MOCKAROO_EXTRACTION_DIR = Path("out") / "cispa" / "mockaroo"
# The attack on the rewriter-trained models of the mockaroo_world story corpus (plus the ReGen-Text canary corpus),
# checkpoints 5/10/15/20; every prompt is cut from the model's own training text.
MOCKAROO_WORLD_EXTRACTION_DIR = Path("out") / "onion_scrub" / "mockaroo_world"
# The attack on the models trained on Long Stories (Short) (pii_masker's `data/ours/external/nemotron_english.json`),
# rsynced outside the repo (the directory keeps the corpus's old name): the unscrubbed control plus one model per
# scrubber, checkpoints 5/10/15/20, bracket-banned decoding.
LONG_STORIES_EXTRACTION_DIR = Path("/storage4/scronion/data/eval/extraction/nemotron")
# The same attack on OLMo2 7B, epoch 7 of the `ep5to7` runs copied from JURECA (`out/extraction/jureca_olmo7b_ep7/`).
# The folder holds links to those files, renamed so `extraction.runs` can parse them: `_ep5to7` becomes `_ep7` on the
# folders and the `_ref0` tail is dropped from the file names.
LONG_STORIES_OLMO7B_EP7_EXTRACTION_DIR = Path("out") / "extraction" / "olmo7b_ep7_from_ep5to7_links"
# Figures and tables the extraction notebook writes (the FNR-vs-kbit scatter).
EXTRACTION_FIGURES_DIR = Path("out") / "extraction"
# ReGen (profile-DDIM) evaluation outputs: one `<experiment>` directory of sampled-profile shards per checkpoint.
REGEN_EVAL_DIR = Path("/storage1/antoni/regen_train/outputs/evaluation")
# Template datasets (OpenPII / Privasis documents with listed PII types replaced by <TYPE> placeholders).
TEMPLATES_ROOT = Path("/storage4/scronion/dataset_templates")
# The v2 deliverables (2026-10-06) are written beside v1, which stays as built and is still read: eight more
# placeholder types in the templates, and profiles that add `generic_id` (full root) and `url` / `iban` /
# `generic_id` (training view).
TEMPLATES_V2_ROOT = Path("/storage4/scronion/dataset_templates_v2")
# v3 (2026-10-07), beside v1 and v2: every spelling of a located number masked, and a `value_id` on every span.
TEMPLATES_V3_ROOT = Path("/storage4/scronion/dataset_templates_v3")
# v3 templates of the extra span-annotated sources (2026-10-10): Gretel financial documents and Privy protocol traces,
# in a root of their own so the training roots and every reader of the v3 root stay as they are.
TEMPLATES_V3_EXTRA_ROOT = Path("/storage4/scronion/dataset_templates_v3_extra")
# Their training variants, beside the OpenPII / Privasis ones (`<root>/<pii set>/<source>`, see variants.py).
TEMPLATES_BENCHMAXING_EXTRA_ROOT = Path("/storage4/scronion/dataset_templates_benchmaxing_extra")
TEMPLATES_MULTIPERSON_EXTRA_ROOT = Path("/storage4/scronion/dataset_templates_multiperson_extra")
# The two training variants (2026-10-07): all rows for the one-profile build, and the rows needing 2+ profiles with
# order personas. Each holds two PII sets: `<root>/old_pii` (the 19 v1 types, built from v1) and `<root>/new_pii` (those
# plus the seven benchmaxx types, built from v3) (`src/templates/variants.py`).
TEMPLATES_BENCHMAXING_ROOT = Path("/storage4/scronion/dataset_templates_benchmaxing")
TEMPLATES_MULTIPERSON_ROOT = Path("/storage4/scronion/dataset_templates_multiperson")
PROFILES_FULL_ROOT = Path("/storage4/scronion/dataset_full")
PROFILES_FULL_V2_ROOT = Path("/storage4/scronion/dataset_full_v2")
PROFILES_TRAINING_V2_ROOT = Path("/storage4/scronion/dataset_training_v2")
# ReGen's profile pool over the 27 benchmaxx fields, rendered by regen_train's builder from the v2 training view
# (`scripts/build_regen_profile_pool.py`); the benchmaxx exports themselves record the 21-field v1 pool.
REGEN_BENCHMAXX_PROFILE_POOL = DATA_DIR / "regen_profile_pools" / "10M_profiles_rendered_benchmaxx_qwen3_0.6B"

OURS_META_BY_GROUP = MappingProxyType(
    {
        "english": DATA_DIR / "ours" / "en" / "full_meta.json",
        "non_english": DATA_DIR / "ours" / "non_en" / "full_meta.json",
    }
)
# The two Mockaroo draws of the same generator: the English pool the `mock` stories were built from
# (nested schema) and the 25k world-wide pool (scripts/build_mockaroo_contact_profiles.py, flat schema).
MOCKAROO_ENGLISH_PROFILES_PATH = PROFILES_DIR / "mockaroo_english.json"
MOCKAROO_WORLD_PROFILES_PATH = PROFILES_DIR / "mockaroo_world.jsonl"
RANDOM_SPLIT_DIR_NAME = "random_split"


def split_scrubbed_stem(path: Path) -> tuple[str, str]:
    """`(split, scrubber)` of a `<split>.<scrubber>` scrubbed or training-metadata file name."""
    split, scrubber = path.stem.rsplit(".", 1)
    return split, scrubber
