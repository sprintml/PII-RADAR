"""Repository paths, so no test depends on the directory pytest was started from."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
SRC_DIR = REPO_ROOT / "src" / "edit_regen"
