"""Filesystem roots of the leakage pipeline, relative to the repository root.

Everything the pipeline writes lands under one root, OUTPUT_ROOT. The inputs it
copies in from elsewhere (bash_scripts/leakage/data/fetch_inputs.bash) stay under
INPUT_ROOT: they are not reproduced by the pipeline, so they are kept apart from
what it produces. bash_scripts/leakage/training/common.bash and
bash_scripts/leakage/attacks/common.bash mirror these defaults for the drivers.

Ported from multimodal_memorization, where the same artifacts lived under
``nemotron/`` (splits), ``models/`` (checkpoints), ``out/onion/informia``
(raw InfoRMIA CSVs) and ``out/informia`` (pickles and evaluation results).
"""

from pathlib import Path

# Model configs and dataset registry (YAML).
CONFIG_ROOT = Path("config/leakage")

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
