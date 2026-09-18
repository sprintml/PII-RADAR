"""Model and tokenizer registration, loading, and checkpoint restoration."""

from __future__ import annotations

from typing import Type

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

from src.edit_regen.config import (
    ModelArguments,
    DecoderLoRAConfig,
    ProfileDDIMConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileVAEConfig,
    TrainableComponentsConfig,
    TrainingArguments,
)

from .checkpoints import (
    load_checkpoint_metadata,
    load_model_checkpoint,
    warm_start_variational_model_checkpoint,
)
from .profile_encoder_decoder import ProfileEncoderDecoder
from .variational_profile_encoder_decoder import VariationalProfileEncoderDecoder
from .vae_profile_ddim import VAEProfileDDIM
from .deterministic_profile_ddim import DeterministicProfileDDIM
from .regen import (
    NonConditionedQwen3RegenLM,
    ProfileConditionedQwen3RegenLM,
    RegenTokenizer,
    TextProfileConditionedQwen3RegenLM,
)

STANDARD_LLM_NAMES = {
    "causal_lm",
    "default_olmo2",
    "default_llama32",
    "default_gemma",
    "default_falcon",
    "smol",
    "profile_lm_smollm",
}
# The autoregressive profile LM is a stock causal LM; it needs its own name
# only so `trainer_class: auto` can reach ProfileLMTrainer and the tokenizer
# can be right-padded (see below).
PROFILE_LM_LLM_NAMES = {"profile_lm_smollm"}
PROFILE_ENCODING_LLM_NAMES = {"profile_encoding_qwen3"}
PROFILE_CONDITIONED_REGEN_LLM_NAMES = {"profile_conditioned_regen_qwen3"}
NON_CONDITIONED_REGEN_LLM_NAMES = {"non_conditioned_regen_qwen3"}
TEXT_PROFILE_CONDITIONED_REGEN_LLM_NAMES = {"text_profile_conditioned_regen_qwen3"}
VAE_PROFILE_DDIM_LLM_NAMES = {"vae_profile_ddim"}
DETERMINISTIC_PROFILE_DDIM_LLM_NAMES = {"deterministic_profile_ddim"}

model_to_cfg = {
    name: AutoConfig
    for name in sorted(
        STANDARD_LLM_NAMES
        | PROFILE_ENCODING_LLM_NAMES
        | PROFILE_CONDITIONED_REGEN_LLM_NAMES
        | NON_CONDITIONED_REGEN_LLM_NAMES
        | TEXT_PROFILE_CONDITIONED_REGEN_LLM_NAMES
    )
}
model_to_llm_for_causal_cls = {
    **{name: AutoModelForCausalLM for name in STANDARD_LLM_NAMES},
    **{name: AutoModelForCausalLM for name in PROFILE_ENCODING_LLM_NAMES},
    "profile_conditioned_regen_qwen3": ProfileConditionedQwen3RegenLM,
    "non_conditioned_regen_qwen3": NonConditionedQwen3RegenLM,
    "text_profile_conditioned_regen_qwen3": TextProfileConditionedQwen3RegenLM,
}
model_to_tokenizer = {
    **{name: AutoTokenizer for name in STANDARD_LLM_NAMES},
    **{name: AutoTokenizer for name in PROFILE_ENCODING_LLM_NAMES},
    **{name: RegenTokenizer for name in PROFILE_CONDITIONED_REGEN_LLM_NAMES},
    **{name: RegenTokenizer for name in NON_CONDITIONED_REGEN_LLM_NAMES},
    **{name: RegenTokenizer for name in TEXT_PROFILE_CONDITIONED_REGEN_LLM_NAMES},
}


def _load_modernbert_profile_encoder(
    model_args: ModelArguments,
    training_args: TrainingArguments,
    latent_dim: int,
):
    """Load the pinned ModernBERT tokenizer/encoder shared by both DDIM variants."""
    shared = {
        "cache_dir": training_args.cache_dir,
        "trust_remote_code": False,
        "revision": model_args.revision,
    }
    shared = {key: value for key, value in shared.items() if value is not None}
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        padding_side="right",
        use_fast=True,
        **shared,
    )
    if tokenizer.pad_token_id is None:
        raise ValueError("Pinned ModernBERT tokenizer has no pad token")
    encoder_model = AutoModel.from_pretrained(
        model_args.model_name_or_path,
        dtype=torch.float32,
        attn_implementation="sdpa",
        **shared,
    )
    encoder_config = ProfileEncoderConfig(
        kind="modernbert",
        hidden_dim=latent_dim,
        depth=int(encoder_model.config.num_hidden_layers),
        num_attention_heads=int(encoder_model.config.num_attention_heads),
        feedforward_dim=int(encoder_model.config.intermediate_size),
        dropout=0.0,
        max_position_embeddings=int(encoder_model.config.max_position_embeddings),
        repository=str(model_args.model_name_or_path),
        revision=str(model_args.revision),
        pretrained=True,
        pooling="mean",
    )
    encoder_config.validate()
    return tokenizer, encoder_model, encoder_config


def initialization_required(model_args: ModelArguments, components) -> bool:
    """Whether a conditioned ReGen build must import a reconstruction adapter.

    ``fresh_loras`` always must: the prior stage's LoRA is merged into the
    frozen decoder its checkpoint was trained against. Otherwise a trained
    checkpoint carries the whole stack, and a run that trains both the encoder
    and the projector builds it from scratch -- pretrained ModernBERT, fresh
    projector and LoRAs -- as the CTC reconstruction presets do.
    """
    components = set(components)
    if "fresh_loras" in components:
        return True
    if model_args.pretrained_ckpt_path is not None:
        return False
    return not {"encoder", "projector"} <= components


def trained_adapters_fold(
    model_args: ModelArguments, components, *, allow_fold: bool = True
) -> bool:
    """Whether the trained checkpoint restores before ``full_decoder`` folds the LoRA.

    ``full_decoder`` folds whatever adapters the decoder carries into its dense
    projections and then trains the whole LM. A trained checkpoint that still
    holds explicit adapters -- the replacement warmup, or any finished LoRA
    stage -- is therefore restored first, so extending it to full fine-tuning
    folds its adapters exactly as a profile-conditioned run folds the
    reconstruction import. A dense (``merged_full``) checkpoint restores after
    the fold, into the dense keys it carries. A ``fresh_loras`` checkpoint's
    adapters sit on a merged prior this treatment does not rebuild, so it is
    left to the identity check to refuse.

    A ReGen with no profile stack never injects LoRA for ``full_decoder`` (see
    ``_attach_stack_free_heads``), so it has nowhere to fold a trained
    checkpoint's explicit adapters into; ``allow_fold=False`` turns that case
    into an error instead of silently attempting the restore.
    """
    if model_args.pretrained_ckpt_path is None or "full_decoder" not in set(components):
        return False
    metadata = load_checkpoint_metadata(model_args.pretrained_ckpt_path)
    explicit = metadata.get("decoder_state") == "explicit_lora"
    if explicit and not allow_fold:
        raise ValueError(
            f"{model_args.pretrained_ckpt_path} still carries explicit LoRA "
            "branches (decoder_state='explicit_lora'), but a ReGen with no "
            "profile stack never folds trained adapters into the base for "
            "full_decoder training. Restore a checkpoint whose decoder_state "
            "is 'merged_full', or train this checkpoint further with "
            "trainable=loras_heads instead."
        )
    return explicit


def load_model_and_tokenizer(
    model_args: ModelArguments,
    training_args: TrainingArguments,
    *,
    profile_encoder_config: ProfileEncoderConfig | None = None,
    profile_projector_config: ProfileProjectorConfig | None = None,
    profile_vae_config: ProfileVAEConfig | None = None,
    decoder_lora_config: DecoderLoRAConfig | None = None,
    trainable_components_config: TrainableComponentsConfig | None = None,
    profile_ddim_config: ProfileDDIMConfig | None = None,
):
    """Load supported text models with native SDPA and optional BF16/FP16."""
    llm_name = model_args.llm_name
    if llm_name in VAE_PROFILE_DDIM_LLM_NAMES:
        if profile_ddim_config is None:
            raise ValueError("vae_profile_ddim requires profile_ddim configuration")
        if training_args.trainer_class != "VAEProfileDDIMTrainer":
            raise ValueError("vae_profile_ddim requires VAEProfileDDIMTrainer")
        if not model_args.vae_checkpoint_path:
            raise ValueError("vae_profile_ddim requires vae_checkpoint_path")
        if any(
            value is not None
            for value in (
                profile_encoder_config,
                profile_projector_config,
                profile_vae_config,
                decoder_lora_config,
                trainable_components_config,
            )
        ):
            raise ValueError(
                "vae_profile_ddim derives its frozen VAE topology from the source "
                "checkpoint and cannot combine profile encoder/decoder groups"
            )
        tokenizer, encoder_model, encoder_config = _load_modernbert_profile_encoder(
            model_args, training_args, profile_ddim_config.latent_dim
        )
        model = VAEProfileDDIM.from_vae_checkpoint(
            encoder_model=encoder_model,
            encoder_config=encoder_config,
            ddim_config=profile_ddim_config,
            checkpoint_path=model_args.vae_checkpoint_path,
        )
        from src.edit_regen.data.cache_utils import tokenizer_fingerprint

        encoder_fingerprint = tokenizer_fingerprint(tokenizer)
        if model.source_metadata.get("encoder_tokenizer_fingerprint") != (
            encoder_fingerprint
        ):
            raise ValueError("Source VAE ModernBERT tokenizer identity is stale")
        model.encoder_tokenizer = tokenizer
        model_args.vae_checkpoint_path = model.source_vae_path
        if model_args.pretrained_ckpt_path is not None:
            restored = load_model_checkpoint(model, model_args.pretrained_ckpt_path)
            model_args.pretrained_ckpt_path = str(restored)
        print(f"Initialized posterior DDIM from VAE: {model.source_vae_path}")
        return model, tokenizer
    if llm_name in DETERMINISTIC_PROFILE_DDIM_LLM_NAMES:
        if profile_ddim_config is None:
            raise ValueError(
                "deterministic_profile_ddim requires profile_ddim configuration"
            )
        if training_args.trainer_class != "DeterministicProfileDDIMTrainer":
            raise ValueError(
                "deterministic_profile_ddim requires DeterministicProfileDDIMTrainer"
            )
        if not model_args.deterministic_checkpoint_path:
            raise ValueError(
                "deterministic_profile_ddim requires deterministic_checkpoint_path"
            )
        if any(
            value is not None
            for value in (
                profile_encoder_config,
                profile_projector_config,
                profile_vae_config,
                decoder_lora_config,
                trainable_components_config,
            )
        ):
            raise ValueError(
                "deterministic_profile_ddim derives its frozen encoder topology "
                "from the source checkpoint and cannot combine profile "
                "encoder/decoder groups"
            )
        tokenizer, encoder_model, encoder_config = _load_modernbert_profile_encoder(
            model_args, training_args, profile_ddim_config.latent_dim
        )
        model = DeterministicProfileDDIM.from_deterministic_checkpoint(
            encoder_model=encoder_model,
            encoder_config=encoder_config,
            ddim_config=profile_ddim_config,
            checkpoint_path=model_args.deterministic_checkpoint_path,
        )
        from src.edit_regen.data.cache_utils import tokenizer_fingerprint

        encoder_fingerprint = tokenizer_fingerprint(tokenizer)
        if model.source_metadata.get("encoder_tokenizer_fingerprint") != (
            encoder_fingerprint
        ):
            raise ValueError("Source ModernBERT tokenizer identity is stale")
        model.encoder_tokenizer = tokenizer
        model_args.deterministic_checkpoint_path = model.source_checkpoint_path
        if model_args.pretrained_ckpt_path is not None:
            restored = load_model_checkpoint(model, model_args.pretrained_ckpt_path)
            model_args.pretrained_ckpt_path = str(restored)
        print(
            "Initialized posterior-free DDIM from deterministic checkpoint: "
            f"{model.source_checkpoint_path}"
        )
        return model, tokenizer
    if profile_ddim_config is not None and llm_name not in (
        VAE_PROFILE_DDIM_LLM_NAMES | DETERMINISTIC_PROFILE_DDIM_LLM_NAMES
    ):
        raise ValueError(
            "profile_ddim settings require llm_name='vae_profile_ddim' or "
            "'deterministic_profile_ddim'"
        )
    if model_args.vae_checkpoint_path is not None:
        raise ValueError("vae_checkpoint_path requires llm_name='vae_profile_ddim'")
    if model_args.deterministic_checkpoint_path is not None:
        raise ValueError(
            "deterministic_checkpoint_path requires "
            "llm_name='deterministic_profile_ddim'"
        )
    if llm_name not in model_to_tokenizer:
        raise ValueError(
            f"Unknown llm_name={llm_name!r}; expected one of "
            f"{sorted(model_to_tokenizer)}"
        )

    shared_kwargs = {
        "cache_dir": training_args.cache_dir,
        "trust_remote_code": model_args.trust_remote_code,
        "revision": model_args.revision,
    }
    shared_kwargs = {
        key: value for key, value in shared_kwargs.items() if value is not None
    }
    profile_encoding = llm_name in PROFILE_ENCODING_LLM_NAMES
    profile_conditioned_regen = llm_name in PROFILE_CONDITIONED_REGEN_LLM_NAMES
    non_conditioned_regen = llm_name in NON_CONDITIONED_REGEN_LLM_NAMES
    text_profile_conditioned_regen = llm_name in TEXT_PROFILE_CONDITIONED_REGEN_LLM_NAMES
    uses_profile_stack = profile_encoding or profile_conditioned_regen
    if uses_profile_stack:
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
    if profile_vae_config is not None and not uses_profile_stack:
        raise ValueError(
            "profile_vae settings require a profile-encoding or "
            "profile-conditioned architecture"
        )
    if profile_encoding and (
        training_args.trainer_class == "VAEProfileEncodingTrainer"
    ) != (profile_vae_config is not None):
        raise ValueError(
            "A VAE profile trainer and profile_vae configuration must be "
            "selected together"
        )
    if (
        profile_vae_config is not None
        and model_args.initialization_ckpt_path is not None
        and model_args.pretrained_ckpt_path is not None
    ):
        raise ValueError(
            "Variational profile runs cannot combine initialization_ckpt_path "
            "with pretrained_ckpt_path"
        )

    tokenizer_cls: Type = model_to_tokenizer[llm_name]
    # Left padding everywhere else: those stacks build their own position ids
    # for it, and generation wants it. Teacher-forced causal-LM training does
    # not -- Llama takes positions from `cache_position` rather than from the
    # attention mask, so a left-padded row would train every real token at the
    # wrong position.
    padding_side = "right" if llm_name in PROFILE_LM_LLM_NAMES else "left"
    tokenizer = tokenizer_cls.from_pretrained(
        model_args.model_name_or_path,
        padding_side=padding_side,
        use_fast=True,
        **shared_kwargs,
    )
    if llm_name in PROFILE_LM_LLM_NAMES:
        # The loss masks padding by value, so padding with EOS -- which is what
        # SmolLM's own config declares -- would mask every EOS label and train a
        # model that never stops. See data/profiles/lm.py.
        from src.edit_regen.data.profiles.lm import PROFILE_LM_PAD_TOKEN

        tokenizer.pad_token = PROFILE_LM_PAD_TOKEN
        if tokenizer.pad_token_id == tokenizer.eos_token_id:
            raise RuntimeError("the profile LM's pad token must differ from EOS")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    profile_tokenizer_fingerprint = None
    encoder_tokenizer_fingerprint = None
    encoder_tokenizer = None
    encoder_model = None
    profile_serialization = None
    if uses_profile_stack:
        from src.edit_regen.data.cache_utils import tokenizer_fingerprint
        from src.edit_regen.data.contracts import PROFILE_SERIALIZATION

        profile_serialization = PROFILE_SERIALIZATION
        profile_tokenizer_fingerprint = tokenizer_fingerprint(tokenizer)
        if profile_encoder_config.kind == "modernbert":
            encoder_shared_kwargs = {
                "cache_dir": training_args.cache_dir,
                "trust_remote_code": False,
                "revision": profile_encoder_config.revision,
            }
            encoder_shared_kwargs = {
                key: value
                for key, value in encoder_shared_kwargs.items()
                if value is not None
            }
            encoder_tokenizer = AutoTokenizer.from_pretrained(
                profile_encoder_config.repository,
                padding_side="right",
                use_fast=True,
                **encoder_shared_kwargs,
            )
            if encoder_tokenizer.pad_token_id is None:
                raise ValueError("Pinned ModernBERT tokenizer has no pad token")
            encoder_tokenizer_fingerprint = tokenizer_fingerprint(
                encoder_tokenizer
            )
            encoder_model_kwargs = {
                **encoder_shared_kwargs,
                "attn_implementation": "sdpa",
            }
            if profile_encoder_config.pretrained:
                encoder_model = AutoModel.from_pretrained(
                    profile_encoder_config.repository,
                    dtype=torch.float32,
                    **encoder_model_kwargs,
                )
            else:
                modernbert_config = AutoConfig.from_pretrained(
                    profile_encoder_config.repository,
                    **encoder_shared_kwargs,
                )
                encoder_model = AutoModel.from_config(
                    modernbert_config,
                    attn_implementation="sdpa",
                ).float()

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
    checkpoint_restored = False
    if profile_encoding:
        profile_model_cls = (
            VariationalProfileEncoderDecoder
            if profile_vae_config is not None
            else ProfileEncoderDecoder
        )
        profile_model_kwargs = {}
        if profile_vae_config is not None:
            profile_model_kwargs["vae_config"] = profile_vae_config
        model = profile_model_cls(
            decoder=model,
            encoder_config=profile_encoder_config,
            projector_config=profile_projector_config,
            encoder_model=encoder_model,
            decoder_lora_config=decoder_lora_config,
            base_model_name_or_path=model_args.model_name_or_path,
            qwen_revision=model_args.revision,
            tokenizer_fingerprint=profile_tokenizer_fingerprint,
            encoder_tokenizer_fingerprint=encoder_tokenizer_fingerprint,
            profile_serialization=profile_serialization,
            **profile_model_kwargs,
        )
        model.encoder_tokenizer = encoder_tokenizer
        if profile_vae_config is not None and model_args.initialization_ckpt_path:
            ancestry = warm_start_variational_model_checkpoint(
                model,
                model_args.initialization_ckpt_path,
            )
            model_args.initialization_ckpt_path = str(
                ancestry["source_checkpoint"]
            )
    elif profile_conditioned_regen:
        if decoder_lora_config is None or trainable_components_config is None:
            raise ValueError(
                "Profile-conditioned ReGen requires decoder_lora and "
                "trainable_components configuration groups"
            )
        components = tuple(trainable_components_config.components)
        if model_args.initialization_ckpt_path is None and initialization_required(
            model_args, components
        ):
            raise ValueError(
                "Profile-conditioned ReGen requires initialization_ckpt_path "
                "unless a trained checkpoint is selected or the run trains its "
                "own encoder and projector (the CTC reconstruction presets), "
                "and every fresh_loras run requires it: the prior stage's LoRA "
                "is merged into the frozen decoder its checkpoint was trained "
                "against"
            )
        model.attach_profile_conditioning(
            encoder_model=encoder_model,
            encoder_config=profile_encoder_config,
            projector_config=profile_projector_config,
            decoder_lora_config=decoder_lora_config,
            trainable_config=trainable_components_config,
            base_model_name_or_path=model_args.model_name_or_path,
            qwen_revision=model_args.revision,
            tokenizer_fingerprint=profile_tokenizer_fingerprint,
            encoder_tokenizer_fingerprint=encoder_tokenizer_fingerprint,
            upsample_factor=model_args.upsample_factor,
            # PAD is both the batch padding and the CTC blank, so the
            # objective introduces no vocabulary of its own.
            slot_token_id=tokenizer.pad_token_id,
            vae_config=profile_vae_config,
        )
        # ``fresh_loras`` merges the prior stage's LoRA into the frozen base
        # and trains new adapters on top, so that merge is part of the base a
        # trained checkpoint assumes: it has to be replayed here, not skipped
        # because a trained checkpoint was selected.
        if model_args.initialization_ckpt_path is not None and (
            model_args.pretrained_ckpt_path is None or "fresh_loras" in components
        ):
            initialized = model.load_reconstruction_initialization(
                model_args.initialization_ckpt_path
            )
            model_args.initialization_ckpt_path = str(initialized)
        if trained_adapters_fold(model_args, components):
            restored = load_model_checkpoint(model, model_args.pretrained_ckpt_path)
            model_args.pretrained_ckpt_path = str(restored)
            checkpoint_restored = True
        model.finalize_trainability()
        model.encoder_tokenizer = encoder_tokenizer
    elif non_conditioned_regen or text_profile_conditioned_regen:
        # Neither has a profile stack: the non-conditioned ablation reads the
        # document alone, the text-conditioned variant reads the profile as
        # tokens of the same row, closed by EOS.
        if trainable_components_config is None:
            raise ValueError(
                "A ReGen without a profile stack requires a trainable_components "
                "configuration group"
            )
        # ``full_decoder`` trains the dense decoder itself, so the attach
        # creates no adapters and the run has no LoRA group to name; every
        # other trainability selection injects them and needs its rank.
        if decoder_lora_config is None and (
            "full_decoder" not in set(trainable_components_config.components)
        ):
            raise ValueError(
                "A ReGen without a profile stack requires a decoder_lora "
                "configuration group unless full_decoder is trainable"
            )
        if model_args.initialization_ckpt_path is not None:
            raise ValueError(
                "A ReGen without a profile stack has nothing to initialize; drop "
                "initialization_ckpt_path (a trained run restores through "
                "pretrained_ckpt_path)"
            )
        from src.edit_regen.data.cache_utils import tokenizer_fingerprint

        model.attach_regen_heads(
            decoder_lora_config=decoder_lora_config,
            trainable_config=trainable_components_config,
            base_model_name_or_path=model_args.model_name_or_path,
            qwen_revision=model_args.revision,
            tokenizer_fingerprint=tokenizer_fingerprint(tokenizer),
            upsample_factor=model_args.upsample_factor,
            slot_token_id=tokenizer.pad_token_id,
            **(
                {"profile_separator_id": tokenizer.eos_token_id}
                if text_profile_conditioned_regen
                else {}
            ),
        )
        if trained_adapters_fold(
            model_args, trainable_components_config.components, allow_fold=False
        ):
            restored = load_model_checkpoint(model, model_args.pretrained_ckpt_path)
            model_args.pretrained_ckpt_path = str(restored)
            checkpoint_restored = True
        model.finalize_trainability()
    print(f"Initialized model from {model_args.model_name_or_path}.")
    if model_args.pretrained_ckpt_path is not None and not checkpoint_restored:
        checkpoint_path = load_model_checkpoint(
            model,
            model_args.pretrained_ckpt_path,
        )
        model_args.pretrained_ckpt_path = str(checkpoint_path)
    return model, tokenizer
