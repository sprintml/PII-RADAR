"""Tiny Qwen3 backbones: big enough to run every code path, small enough for CPU."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

TINY_QWEN = dict(
    vocab_size=32,
    hidden_size=8,
    intermediate_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=4,
    max_position_embeddings=32,
    tie_word_embeddings=True,
    use_cache=False,
)

# Wide enough for LoRA ranks and attention-backend comparisons to mean something.
SMALL_QWEN = dict(
    TINY_QWEN,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    head_dim=8,
    max_position_embeddings=16,
    tie_word_embeddings=False,
)


def tiny_qwen_config(**overrides) -> Qwen3Config:
    return Qwen3Config(**{**TINY_QWEN, **overrides})


def small_qwen_config(**overrides) -> Qwen3Config:
    return Qwen3Config(**{**SMALL_QWEN, **overrides})


def frozen_qwen(config: Qwen3Config | None = None, dtype=torch.float32) -> Qwen3ForCausalLM:
    """A frozen causal LM in eval mode."""
    model = Qwen3ForCausalLM(config or small_qwen_config()).to(dtype=dtype)
    model.requires_grad_(False)
    return model.eval()
