"""Static constants used by configuration argument handling."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config" / "run"

MODERNBERT_REPOSITORY = "answerdotai/ModernBERT-base"
MODERNBERT_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
MODERNBERT_HIDDEN_SIZE = 768
