"""Process environment: the `.env` file, the Hugging Face cache and the data-universe stamp."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[4]  # the regen_train checkout (src/edit_regen/datagen/common/env.py)
DEFAULT_HF_HOME = "/storage3/huggingface"

# Stamp of the data universe every artifact of one rebuild belongs to. Bump it only when generation
# or matching semantics change: artifacts carrying different stamps must never be joined, and the
# blind-MIA leftover cache discards itself when it moves.
DATA_UNIVERSE = "2026-09-02"


def load_project_env() -> None:
    """Load the repo's `.env` and point the Hugging Face cache at shared storage."""
    load_dotenv(PROJECT_ROOT / ".env")
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
