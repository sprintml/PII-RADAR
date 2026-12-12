"""Data locations of the datagen pipelines and the one file-name rule every reader of `data/scrubbed` shares."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

# src/datagen/common/paths.py -> repository root.
REPO_ROOT = Path(__file__).resolve().parents[3]
# The stories, profiles, corpora, benchmarks and scrubbed outputs the pipelines read (git-ignored).
DATA_DIR = REPO_ROOT / "data" / "datagen"
# The shared profile and template datasets (git-ignored; a link to the shared copy).
DATASETS_DIR = REPO_ROOT / "data" / "datasets"
PROFILES_DIR = DATA_DIR / "profiles"
CORPORA_DIR = DATA_DIR / "corpora"
BENCHMARKS_DIR = DATA_DIR / "benchmarks"
PRIVASIS_DIR = DATA_DIR / "privasis"
SCRUBBED_DIR = DATA_DIR / "scrubbed"
EVAL_DIR = DATA_DIR / "eval"
TRAINING_METADATA_DIR = DATA_DIR / "training_metadata"
CANARIES_DIR = DATA_DIR / "canaries"
# Where `commands.pii_quality` writes its verdicts, reports and filtered copies.
QUALITY_ROOT = DATA_DIR / "pii_quality"
# Template datasets (OpenPII / Privasis documents with listed PII types replaced by <TYPE> placeholders).
TEMPLATES_ROOT = DATASETS_DIR / "dataset_templates"
# The v2 deliverables (2026-10-06) are written beside v1, which stays as built and is still read: eight more
# placeholder types in the templates, and profiles that add `generic_id` (full root) and `url` / `iban` /
# `generic_id` (training view).
TEMPLATES_V2_ROOT = DATASETS_DIR / "dataset_templates_v2"
# v3 (2026-10-07), beside v1 and v2: every spelling of a located number masked, and a `value_id` on every span.
TEMPLATES_V3_ROOT = DATASETS_DIR / "dataset_templates_v3"
# v3 templates of the extra span-annotated sources (2026-10-10): Gretel financial documents and Privy protocol traces,
# in a root of their own so the training roots and every reader of the v3 root stay as they are.
TEMPLATES_V3_EXTRA_ROOT = DATASETS_DIR / "dataset_templates_v3_extra"
# The training variant (2026-10-07): the rows needing 2+ profiles, with order personas. It holds two PII sets:
# `<root>/old_pii` (the 19 v1 types, built from v1) and `<root>/new_pii` (those plus the seven v2 training-view types,
# built from v3) (`templates/variants.py`).
TEMPLATES_MULTIPERSON_ROOT = DATASETS_DIR / "dataset_templates_multiperson"
PROFILES_FULL_ROOT = DATASETS_DIR / "dataset_full"
PROFILES_FULL_V2_ROOT = DATASETS_DIR / "dataset_full_v2"

OURS_META_BY_GROUP = MappingProxyType(
    {
        "english": DATA_DIR / "ours" / "en" / "full_meta.json",
        "non_english": DATA_DIR / "ours" / "non_en" / "full_meta.json",
    }
)
# The English Mockaroo pool the `mock` stories were built from (nested schema).
MOCKAROO_ENGLISH_PROFILES_PATH = PROFILES_DIR / "mockaroo_english.json"
RANDOM_SPLIT_DIR_NAME = "random_split"


def split_scrubbed_stem(path: Path) -> tuple[str, str]:
    """`(split, scrubber)` of a `<split>.<scrubber>` scrubbed or training-metadata file name."""
    split, scrubber = path.stem.rsplit(".", 1)
    return split, scrubber
