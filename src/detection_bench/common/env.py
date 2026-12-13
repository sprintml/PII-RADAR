"""Process environment: the `.env` file, the Hugging Face cache and the data-universe stamp."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # src/detection_bench/common/env.py -> repository root
# Hugging Face's own default cache location, computed the way the library does. A shared cache is configured per
# machine by setting `HF_HOME` in the repository's `.env` (which `load_project_env` loads) or in the environment.
DEFAULT_HF_HOME = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "huggingface")

# Stamp of the data universe every artifact of one rebuild belongs to. Bump it only when generation
# or matching semantics change: artifacts carrying different stamps must never be joined, and the
# blind-MIA leftover cache discards itself when it moves.
DATA_UNIVERSE = "2026-09-02"


def load_project_env() -> None:
    """Load the repo's `.env`, then default the Hugging Face cache to its standard location unless `HF_HOME` is set."""
    load_dotenv(PROJECT_ROOT / ".env")
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
