"""Model and tokenizer registration, loading, and checkpoint restoration."""

from __future__ import annotations

from typing import Type

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.edit_regen.config import (
    ModelArguments,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    TrainingArguments,
)

from .checkpoints import load_model_checkpoint
from .profile_encoder_decoder import ProfileEncoderDecoder
from .regen import Qwen3RegenLM, RegenTokenizer

STANDARD_LLM_NAMES = {
    "causal_lm",
    "default_olmo2",
    "default_llama32",
    "default_gemma",
    "default_falcon",
    "smol",
}
REGEN_LLM_NAMES = {"regen_qwen3", "regen_qwen3_0.6B"}
PROFILE_ENCODING_LLM_NAMES = {"profile_encoding_qwen3"}

model_to_cfg = {
    name: AutoConfig
    for name in sorted(
        STANDARD_LLM_NAMES | REGEN_LLM_NAMES | PROFILE_ENCODING_LLM_NAMES
    )
}
model_to_llm_for_causal_cls = {
    **{name: AutoModelForCausalLM for name in STANDARD_LLM_NAMES},
    **{name: AutoModelForCausalLM for name in PROFILE_ENCODING_LLM_NAMES},
    "regen_qwen3": Qwen3RegenLM,
    "regen_qwen3_0.6B": Qwen3RegenLM,
}
model_to_tokenizer = {
    **{name: AutoTokenizer for name in STANDARD_LLM_NAMES},
    **{name: RegenTokenizer for name in PROFILE_ENCODING_LLM_NAMES},
    "regen_qwen3": RegenTokenizer,
    "regen_qwen3_0.6B": RegenTokenizer,
}


def load_model_and_tokenizer(
    model_args: ModelArguments,
    training_args: TrainingArguments,
    *,
    profile_encoder_config: ProfileEncoderConfig | None = None,
    profile_projector_config: ProfileProjectorConfig | None = None,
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
    shared_kwargs = {
        key: value for key, value in shared_kwargs.items() if value is not None
    }
    profile_encoding = llm_name in PROFILE_ENCODING_LLM_NAMES
    if profile_encoding:
        if profile_encoder_config is None or profile_projector_config is None:
            raise ValueError(
                "Profile-encoding architectures require both profile_encoder "
                "and profile_projector configuration groups"
            )
    elif profile_encoder_config is not None or profile_projector_config is not None:
        raise ValueError(
            "profile_encoder/profile_projector settings require a "
            "profile-encoding architecture"
        )

    tokenizer_cls: Type = model_to_tokenizer[llm_name]
    tokenizer = tokenizer_cls.from_pretrained(
        model_args.model_name_or_path,
        padding_side="left",
        use_fast=True,
        **shared_kwargs,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    profile_token_ids = None
    profile_tokenizer_fingerprint = None
    if profile_encoding:
        from src.edit_regen.data.privasis_profiles import add_profile_special_tokens
        from src.edit_regen.data.synthetic_pii_cache import tokenizer_fingerprint

        profile_token_ids = add_profile_special_tokens(tokenizer)
        profile_tokenizer_fingerprint = tokenizer_fingerprint(tokenizer)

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
    if profile_encoding:
        input_embeddings = model.get_input_embeddings()
        output_embeddings = model.get_output_embeddings()
        required_vocabulary = max(profile_token_ids.values()) + 1
        available_vocabulary = min(
            input_embeddings.num_embeddings,
            output_embeddings.out_features,
        )
        if required_vocabulary > available_vocabulary:
            model.resize_token_embeddings(max(len(tokenizer), required_vocabulary))
    if hasattr(tokenizer, "copy_token_id"):
        model.copy_token_id = int(tokenizer.copy_token_id)
    if profile_encoding:
        model = ProfileEncoderDecoder(
            decoder=model,
            encoder_config=profile_encoder_config,
            projector_config=profile_projector_config,
            profile_token_ids=profile_token_ids,
            base_model_name_or_path=model_args.model_name_or_path,
            tokenizer_fingerprint=profile_tokenizer_fingerprint,
        )
    print(f"Initialized model from {model_args.model_name_or_path}.")
    if model_args.pretrained_ckpt_path is not None:
        checkpoint_path = load_model_checkpoint(
            model,
            model_args.pretrained_ckpt_path,
        )
        model_args.pretrained_ckpt_path = str(checkpoint_path)
    return model, tokenizer
