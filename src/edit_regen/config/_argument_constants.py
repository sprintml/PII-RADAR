"""Static constants used by configuration argument handling."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config" / "pii-radar"

# The decoder tokenizer every profile cache is built with. Pinned so a cache
# and the model that reads it cannot drift apart silently.
QWEN_REPOSITORY = "Qwen/Qwen3-0.6B"
QWEN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
