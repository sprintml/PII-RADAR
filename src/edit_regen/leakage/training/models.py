"""Target / reference LLM loading for the leakage pipeline.

Ported from multimodal_memorization's ``src/onion_scrub/models/__init__.py``,
keeping only the plain Hugging Face causal LMs of the paper: OLMo2 1B/7B and
Gemma3 1B. Fine-tuned weights are a full ``model.state_dict()`` saved as
``non_lora_trainables.bin`` and loaded over the base model with
``model_args.pretrained_ckpt_path``.
"""

from __future__ import annotations

from typing import Type

import torch
from transformers import (
    AutoTokenizer,
    Gemma3ForCausalLM,
    Olmo2ForCausalLM,
)

CHECKPOINT_FILENAME = "non_lora_trainables.bin"

model_to_llm_for_causal_cls = {
    "default_olmo2": Olmo2ForCausalLM,
    "default_gemma": Gemma3ForCausalLM,
}
model_to_tokenizer = {name: AutoTokenizer for name in model_to_llm_for_causal_cls}


def model_dtype(training_args) -> torch.dtype:
    """The dtype the model is loaded in: bf16/fp16 when training in it."""
    if getattr(training_args, "fp16", False):
        return torch.float16
    if getattr(training_args, "bf16", False):
        return torch.bfloat16
    return torch.float32


def load_pretrained_weights(model, checkpoint_path: str | None) -> None:
    """Load a ``non_lora_trainables.bin`` state dict over ``model``."""
    if checkpoint_path is None:
        return
    print(f"Loading fine-tuned weights from: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if not set(state_dict) & set(model.state_dict()):
        preview = list(state_dict)[:10]
        raise ValueError(
            "No checkpoint keys matched model parameters. "
            f"Checkpoint: {checkpoint_path}. Example keys: {preview}"
        )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Initialized model from checkpoint: {checkpoint_path}")
    print(f"  Missing keys: {len(missing)}")
    print(f"  Unexpected keys: {len(unexpected)}")


# The source's private name, kept for ported callers.
_load_pretrained_weights_if_any = load_pretrained_weights


def load_model_and_tokenizer(model_args, training_args):
    """Load a text-only causal LM and its left-padding tokenizer.

    ``model_args.llm_name`` selects the class, ``model_name_or_path`` the base
    weights, and ``pretrained_ckpt_path`` optional fine-tuned weights on top.
    The model is loaded in bf16 when ``training_args.bf16`` (as every config
    in config/leakage/models sets), else fp16 or fp32.
    """
    if model_args.llm_name not in model_to_llm_for_causal_cls:
        raise ValueError(
            f"Unknown llm_name={model_args.llm_name!r}. "
            f"Expected one of: {sorted(model_to_llm_for_causal_cls)}"
        )
    cache_kwargs = {}
    if getattr(training_args, "cache_dir", None):
        cache_kwargs["cache_dir"] = training_args.cache_dir

    tokenizer_cls: Type = model_to_tokenizer[model_args.llm_name]
    tokenizer = tokenizer_cls.from_pretrained(
        model_args.model_name_or_path, padding_side="left", **cache_kwargs
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_kwargs = dict(cache_kwargs, dtype=model_dtype(training_args))
    # Gemma3 + sdpa gives NaN logits on left-padded batches (fully masked
    # pad rows poison the other positions); eager attention does not.
    if model_args.llm_name == "default_gemma":
        model_kwargs["attn_implementation"] = "eager"
    model_cls: Type = model_to_llm_for_causal_cls[model_args.llm_name]
    model = model_cls.from_pretrained(model_args.model_name_or_path, **model_kwargs)
    print(f"Initialized model from {model_args.model_name_or_path}.")

    load_pretrained_weights(model, model_args.pretrained_ckpt_path)
    return model, tokenizer


__all__ = [
    "CHECKPOINT_FILENAME",
    "load_model_and_tokenizer",
    "load_pretrained_weights",
    "model_dtype",
    "model_to_llm_for_causal_cls",
    "model_to_tokenizer",
]
