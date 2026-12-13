"""Repo-relative locations of the detection benchmark and the one file-name rule every reader of
`data/detection_bench/scrubbed` shares."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

# src/detection_bench/common/paths.py -> repository root.
REPO_ROOT = Path(__file__).resolve().parents[3]
# The profiles, benchmarks, scrubbed outputs and evaluation caches the benchmark reads and writes (git-ignored).
DATA_DIR = REPO_ROOT / "data" / "detection_bench"
# Figures, tables and run outputs of the benchmark commands (git-ignored).
OUTPUTS_DIR = REPO_ROOT / "outputs" / "detection_bench"
PROFILES_DIR = DATA_DIR / "profiles"
BENCHMARKS_DIR = DATA_DIR / "benchmarks"
SCRUBBED_DIR = DATA_DIR / "scrubbed"
EVAL_DIR = DATA_DIR / "eval"
BENCHMARK_EVAL_DIR = EVAL_DIR / "benchmarks"
BENCHMARK_POPULATIONS_DIR = EVAL_DIR / "benchmark_populations"
BENCHMARK_CALIBRATION_DIR = EVAL_DIR / "benchmark_calibration"
TRAINING_METADATA_DIR = DATA_DIR / "training_metadata"
# Built story corpora (`<corpus>/documents.jsonl`), read by the `corpora` data-quality adapter.
CORPORA_DIR = DATA_DIR / "corpora"
# Data-quality reference data (`pii_quality`): the gazetteer arrays and postal registries under `reference/`.
QUALITY_ROOT = DATA_DIR / "pii_quality"
# PII-RADAR (profile-DDIM) evaluation outputs, as the model's evaluation in this repository writes them: one
# `<experiment>` directory of sampled-profile shards per checkpoint.
RADAR_EVAL_DIR = REPO_ROOT / "outputs" / "evaluation"

OURS_META_BY_GROUP = MappingProxyType(
    {
        "english": DATA_DIR / "ours" / "en" / "full_meta.json",
        "non_english": DATA_DIR / "ours" / "non_en" / "full_meta.json",
    }
)
# The two Mockaroo draws of the same generator: the English pool the `mock` stories were built from
# (nested schema) and the 25k world-wide pool (`src/datagen/commands/build_mockaroo_contact_profiles.py`, flat schema).
MOCKAROO_ENGLISH_PROFILES_PATH = PROFILES_DIR / "mockaroo_english.json"
MOCKAROO_WORLD_PROFILES_PATH = PROFILES_DIR / "mockaroo_world.jsonl"
RANDOM_SPLIT_DIR_NAME = "random_split"


def split_scrubbed_stem(path: Path) -> tuple[str, str]:
    """`(split, scrubber)` of a `<split>.<scrubber>` scrubbed or training-metadata file name."""
    split, scrubber = path.stem.rsplit(".", 1)
    return split, scrubber
