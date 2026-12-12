"""Filesystem roots of the leakage pipeline, relative to the repository root.

Ported from multimodal_memorization, where the same artifacts lived under
``nemotron/`` (datasets), ``models/`` (checkpoints), ``out/onion/informia``
(raw InfoRMIA CSVs) and ``out/informia`` (pickles and evaluation results).
"""

from pathlib import Path

# Member / non-member splits: DATA_ROOT/<treatment>/text_pretrain_{members,non_members}.json
DATA_ROOT = Path("data/leakage/long_stories_short")
# Scrubber outputs the splits are built from (rewritten / masked JSONL per scrubber).
SCRUBBED_ROOT = DATA_ROOT / "scrubbed"
# User profiles keyed by user_id, read by both attacks (source: /storage4/scronion/profiles/nemotron.json).
PROFILES_PATH = DATA_ROOT / "profiles.json"
# Model configs and dataset registry (YAML).
CONFIG_ROOT = Path("config/leakage")
# Trained target/reference checkpoints: MODELS_ROOT/<method>/<config>/
MODELS_ROOT = Path("outputs/leakage")
# Raw per-PII InfoRMIA scores: INFORMIA_ROOT/<method>/<config>_ref_<i>/<dataset>.csv
INFORMIA_ROOT = Path("evaluation_outputs/leakage/informia")
# Greedy-extraction generations: EXTRACTION_ROOT/<method>/<config>/...
EXTRACTION_ROOT = Path("evaluation_outputs/leakage/extraction")
# Reference pickles and bootstrapped results: RESULTS_ROOT/<method>/...
RESULTS_ROOT = Path("evaluation_outputs/leakage/results")
