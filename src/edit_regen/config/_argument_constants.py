"""Static constants used by configuration argument handling."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config" / "run"

MODERNBERT_REPOSITORY = "answerdotai/ModernBERT-base"
MODERNBERT_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
MODERNBERT_HIDDEN_SIZE = 768

# The decoder tokenizer every profile cache is built with. Pinned so a cache
# and the model that reads it cannot drift apart silently.
QWEN_REPOSITORY = "Qwen/Qwen3-0.6B"
QWEN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

# The backbone and tokenizer of the autoregressive profile LM. Pinned for
# the same reason as the Qwen pair: its cache stores SmolLM token ids, so a
# tokenizer change is a cache change.
SMOLLM_REPOSITORY = "HuggingFaceTB/SmolLM-135M"
SMOLLM_REVISION = "1d461723eec654e65efdc40cf49301c89c0c92f4"
