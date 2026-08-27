"""Public Hugging Face model loading for standalone Edit ReGen."""

from __future__ import annotations

from pathlib import Path
from typing import Type

import torch
from safetensors.torch import load_file as load_safetensors
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.edit_regen.regen_tokenizer import RegenTokenizer
from src.edit_regen.text_config import ModelArguments, TrainingArguments

from .regen import RegenLM

STANDARD_LLM_NAMES = {
    "default_olmo2",
    "default_llama32",
    "default_gemma",
    "default_falcon",
    "smol",
}
REGEN_LLM_NAMES = {"regen_qwen3_0.6B"}

model_to_cfg = {
    name: AutoConfig for name in sorted(STANDARD_LLM_NAMES | REGEN_LLM_NAMES)
}
model_to_llm_for_causal_cls = {
    **{name: AutoModelForCausalLM for name in STANDARD_LLM_NAMES},
    "regen_qwen3_0.6B": RegenLM,
}
model_to_tokenizer = {
    **{name: AutoTokenizer for name in STANDARD_LLM_NAMES},
    "regen_qwen3_0.6B": RegenTokenizer,
}


def _checkpoint_file(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    if path.is_file():
        return path
    if path.is_dir():
        for filename in (
            "regen_state.pt",
            "model.safetensors",
            "pytorch_model.bin",
            "non_lora_trainables.bin",
        ):
            candidate = path / filename
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        return load_safetensors(str(path), device="cpu")
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and isinstance(loaded.get("state_dict"), dict):
        loaded = loaded["state_dict"]
    if not isinstance(loaded, dict):
        raise TypeError(f"Checkpoint {path} does not contain a state dictionary")
    return loaded


def _load_pretrained_weights_if_any(model, checkpoint_path: str | None) -> None:
    if checkpoint_path is None:
        return
    path = _checkpoint_file(checkpoint_path)
    state_dict = _load_state_dict(path)
    matched = set(state_dict).intersection(model.state_dict())
    if not matched:
        raise ValueError(
            f"No checkpoint keys from {path} match the selected model; "
            f"examples: {list(state_dict)[:10]}"
        )
    incompatible = model.load_state_dict(state_dict, strict=False)
    print(f"Initialized model from checkpoint: {path}")
    print(f"  Matched keys: {len(matched)}")
    print(f"  Missing keys: {len(incompatible.missing_keys)}")
    print(f"  Unexpected keys: {len(incompatible.unexpected_keys)}")


def load_model_and_tokenizer(
    model_args: ModelArguments, training_args: TrainingArguments
):
    """Load supported text models with native SDPA and optional BF16/FP16."""
    llm_name = model_args.llm_name
    if llm_name not in model_to_tokenizer:
        raise ValueError(
            f"Unknown llm_name={llm_name!r}; expected one of "
            f"{sorted(model_to_tokenizer)}"
        )

    shared_kwargs = {
        "cache_dir": training_args.cache_dir,
        "trust_remote_code": model_args.trust_remote_code,
    }
    shared_kwargs = {key: value for key, value in shared_kwargs.items() if value is not None}
    tokenizer_cls: Type = model_to_tokenizer[llm_name]
    tokenizer = tokenizer_cls.from_pretrained(
        model_args.model_name_or_path,
        padding_side="left",
        use_fast=True,
        **shared_kwargs,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_kwargs = {
        **shared_kwargs,
        "attn_implementation": model_args.attn_implementation,
    }
    if training_args.fp16:
        model_kwargs["dtype"] = torch.float16
    elif training_args.bf16:
        model_kwargs["dtype"] = torch.bfloat16
    model_cls: Type = model_to_llm_for_causal_cls[llm_name]
    model = model_cls.from_pretrained(model_args.model_name_or_path, **model_kwargs)
    if hasattr(tokenizer, "copy_token_id"):
        model.copy_token_id = int(tokenizer.copy_token_id)
    print(f"Initialized model from {model_args.model_name_or_path}.")
    _load_pretrained_weights_if_any(model, model_args.pretrained_ckpt_path)
    return model, tokenizer
