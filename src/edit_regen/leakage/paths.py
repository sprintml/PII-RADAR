"""Filesystem roots of the leakage pipeline, relative to the repository root (REPO_ROOT).

Everything the pipeline writes lands under one root, OUTPUT_ROOT. The inputs it
copies in from elsewhere (bash_scripts/leakage/data/fetch_inputs.bash) stay under
INPUT_ROOT: they are not reproduced by the pipeline, so they are kept apart from
what it produces. bash_scripts/leakage/training/common.bash and
bash_scripts/leakage/attacks/common.bash mirror these defaults for the drivers.

Ported from multimodal_memorization, where the same artifacts lived under
``nemotron/`` (splits), ``models/`` (checkpoints), ``out/onion/informia``
(raw InfoRMIA CSVs) and ``out/informia`` (pickles and evaluation results).
"""

import os
from pathlib import Path

# src/edit_regen/leakage/paths.py -> repository root.
REPO_ROOT = Path(__file__).resolve().parents[3]

# Model configs and dataset registry (YAML).
CONFIG_ROOT = Path("config/leakage")
# config/leakage/datasets/*.yaml: dataset task name -> {_target_, metadata_paths, ...}.
DATASET_CONFIG_DIR = CONFIG_ROOT / "datasets"
# config/leakage/models/<method>.yaml: the training configs of one method.
MODEL_CONFIG_DIR = CONFIG_ROOT / "models"

# --- Inputs, fetched from elsewhere ---
INPUT_ROOT = Path("data/leakage")
# Scrubber outputs the splits are built from (rewritten / masked JSONL per scrubber).
SCRUBBED_ROOT = INPUT_ROOT / "long_stories_short" / "scrubbed"
# User profiles keyed by user_id, read by both attacks (source: /storage4/scronion/profiles/nemotron.json).
PROFILES_PATH = INPUT_ROOT / "long_stories_short" / "profiles.json"
# INPUT_ROOT / "dclm.jsonl" holds the DCLM documents of config/leakage/datasets/dclm.yaml.

# --- Outputs: every artifact the pipeline writes ---
OUTPUT_ROOT = Path("outputs/leakage")
# Member / non-member splits: SPLITS_ROOT/<treatment>/text_pretrain_{members,non_members}.json,
# beside the build's side files (pii_floor_injected.json, *_stats.json).
SPLITS_ROOT = OUTPUT_ROOT / "splits"
# Trained target/reference checkpoints: MODELS_ROOT/<method>/<config>_ref_<i>[_ep<N>]/
MODELS_ROOT = OUTPUT_ROOT / "models"
# Raw per-PII InfoRMIA scores: INFORMIA_ROOT/<method>/<config>_ref_<i>/<dataset>.csv
INFORMIA_ROOT = OUTPUT_ROOT / "informia"
# Greedy-extraction generations: EXTRACTION_ROOT/<method>/<config>_ref_<i>_ep<N>/...
EXTRACTION_ROOT = OUTPUT_ROOT / "extraction"
# Reference pickles, bootstrapped results, detection rates, extraction parquets and gains: RESULTS_ROOT/<method>/...
RESULTS_ROOT = OUTPUT_ROOT / "results"


def resolve_repo_path(path: str | os.PathLike) -> Path:
    """``path`` as given when it exists (absolute or relative to the CWD), else under the repository root.

    The dataset registry stores paths relative to the repository root (``outputs/leakage/splits/...``),
    as the source did relative to its own root; this keeps them loadable from any CWD.
    """
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return REPO_ROOT / candidate
