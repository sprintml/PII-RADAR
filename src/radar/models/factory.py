"""Model and tokenizer registration, loading, and checkpoint restoration."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.radar.config import (
    DecoderLoRAConfig,
    TextModelArguments,
    TextTrainingArguments,
    TrainableComponentsConfig,
)

from .checkpoints import load_checkpoint_metadata, load_model_checkpoint
from .radar import (
    NonConditionedQwen3RadarLM,
    RadarTokenizer,
    TextProfileConditionedQwen3RadarLM,
)

STANDARD_LLM_NAMES = {
    "causal_lm",
    "default_olmo2",
    "default_llama32",
    "default_gemma",
    "default_falcon",
    "smol",
}
NON_CONDITIONED_RADAR_LLM_NAMES = {"non_conditioned_radar_qwen3"}
TEXT_PROFILE_CONDITIONED_RADAR_LLM_NAMES = {"text_profile_conditioned_radar_qwen3"}
RADAR_LLM_NAMES = NON_CONDITIONED_RADAR_LLM_NAMES | TEXT_PROFILE_CONDITIONED_RADAR_LLM_NAMES

model_to_llm_for_causal_cls = {
    **{name: AutoModelForCausalLM for name in STANDARD_LLM_NAMES},
    "non_conditioned_radar_qwen3": NonConditionedQwen3RadarLM,
    "text_profile_conditioned_radar_qwen3": TextProfileConditionedQwen3RadarLM,
}
model_to_tokenizer = {
    **{name: AutoTokenizer for name in STANDARD_LLM_NAMES},
    **{name: RadarTokenizer for name in RADAR_LLM_NAMES},
}


def _require_dense_checkpoint_for_full_decoder(
    model_args: TextModelArguments, components
) -> None:
    """Refuse a trained checkpoint that still carries LoRA under ``full_decoder``.

    ``full_decoder`` trains the dense decoder itself, so a PII-RADAR model never injects
    LoRA for it (see ``Qwen3RadarLM.attach_radar_heads``) and has nowhere to
    fold a trained checkpoint's explicit adapters into. A dense
    (``merged_full``) checkpoint restores after the fold, into the dense keys
    it carries; one that still holds explicit adapters is an error rather than
    a silently attempted restore.
    """
    if model_args.pretrained_ckpt_path is None or "full_decoder" not in set(components):
        return
    metadata = load_checkpoint_metadata(model_args.pretrained_ckpt_path)
    if metadata.get("decoder_state") == "explicit_lora":
        raise ValueError(
            f"{model_args.pretrained_ckpt_path} still carries explicit LoRA "
            "branches (decoder_state='explicit_lora'), but a PII-RADAR model never folds "
            "trained adapters into the base for full_decoder training. Restore a "
            "checkpoint whose decoder_state is 'merged_full', or train this "
            "checkpoint further with trainable=loras_heads instead."
        )


def _attach_radar_heads(
    model,
    tokenizer,
    model_args: TextModelArguments,
    *,
    decoder_lora_config: DecoderLoRAConfig | None,
    trainable_components_config: TrainableComponentsConfig | None,
) -> None:
    """Attach and configure the PII-RADAR heads on a freshly loaded backbone.

    The non-conditioned ablation reads the document alone, the text-conditioned
    variant reads the profile as tokens of the same row, closed by EOS.
    """
    llm_name = model_args.llm_name
    if trainable_components_config is None:
        raise ValueError("A PII-RADAR model requires a trainable_components configuration group")
    if (model_args.prefix_profiles != 1
            and llm_name not in TEXT_PROFILE_CONDITIONED_RADAR_LLM_NAMES):
        raise ValueError(f"{llm_name} reads no profile prefix, so prefix_profiles must be 1")
    # ``full_decoder`` trains the dense decoder itself, so the attach
    # creates no adapters and the run has no LoRA group to name; every
    # other trainability selection injects them and needs its rank.
    if decoder_lora_config is None and (
        "full_decoder" not in set(trainable_components_config.components)
    ):
        raise ValueError(
            "A PII-RADAR model requires a decoder_lora configuration group unless "
            "full_decoder is trainable"
        )
    from src.radar.data.cache_utils import tokenizer_fingerprint

    model.attach_radar_heads(
        decoder_lora_config=decoder_lora_config,
        trainable_config=trainable_components_config,
        base_model_name_or_path=model_args.model_name_or_path,
        qwen_revision=model_args.revision,
        tokenizer_fingerprint=tokenizer_fingerprint(tokenizer),
        upsample_factor=model_args.upsample_factor,
        # PAD is both the batch padding and the CTC blank, so the
        # objective introduces no vocabulary of its own.
        slot_token_id=tokenizer.pad_token_id,
        attention_mode=model_args.attention_mode,
        replacement_objective=model_args.replacement_objective,
        **(
            {"profile_separator_id": tokenizer.eos_token_id,
             "prefix_profiles": model_args.prefix_profiles}
            if llm_name in TEXT_PROFILE_CONDITIONED_RADAR_LLM_NAMES
            else {}
        ),
    )
    _require_dense_checkpoint_for_full_decoder(
        model_args, trainable_components_config.components
    )
    model.finalize_trainability()


def load_model_and_tokenizer(
    model_args: TextModelArguments,
    training_args: TextTrainingArguments,
    *,
    decoder_lora_config: DecoderLoRAConfig | None = None,
    trainable_components_config: TrainableComponentsConfig | None = None,
):
    """Load supported text models with native SDPA and optional BF16/FP16."""
    llm_name = model_args.llm_name
    if llm_name not in model_to_tokenizer:
        raise ValueError(
            f"Unknown llm_name={llm_name!r}; expected one of "
            f"{sorted(model_to_tokenizer)}"
        )
    radar = llm_name in RADAR_LLM_NAMES
    if not radar and (
        decoder_lora_config is not None or trainable_components_config is not None
    ):
        raise ValueError(
            "decoder_lora/trainable_components settings require a PII-RADAR architecture"
        )

    shared_kwargs = {
        key: value
        for key, value in {
            "cache_dir": training_args.cache_dir,
            "trust_remote_code": model_args.trust_remote_code,
            "revision": model_args.revision,
        }.items()
        if value is not None
    }
    # Left padding: the PII-RADAR model builds its own position ids for it, and
    # generation wants it.
    tokenizer = model_to_tokenizer[llm_name].from_pretrained(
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
    model = model_to_llm_for_causal_cls[llm_name].from_pretrained(
        model_args.model_name_or_path, **model_kwargs
    )
    if hasattr(tokenizer, "copy_token_id"):
        model.copy_token_id = int(tokenizer.copy_token_id)
    if radar:
        _attach_radar_heads(
            model,
            tokenizer,
            model_args,
            decoder_lora_config=decoder_lora_config,
            trainable_components_config=trainable_components_config,
        )
    print(f"Initialized model from {model_args.model_name_or_path}.")
    if model_args.pretrained_ckpt_path is not None:
        checkpoint_path = load_model_checkpoint(model, model_args.pretrained_ckpt_path)
        model_args.pretrained_ckpt_path = str(checkpoint_path)
    return model, tokenizer
