"""Dataclass-based argument containers for Edit ReGen."""

from __future__ import annotations

import math
from dataclasses import dataclass

from transformers import TrainingArguments as HFTrainingArguments

from ._argument_constants import (
    MODERNBERT_HIDDEN_SIZE,
    MODERNBERT_REPOSITORY,
    MODERNBERT_REVISION,
)
from src.edit_regen.data.contracts import PROFILE_SCHEMAS

# Layout conditioning is one count per field of the corpus being trained on, so
# the only valid widths are the registered schemas' (Privasis 20, 10M pool 21).
KNOWN_PROFILE_SCHEMA_SIZES = frozenset(
    len(schema.keys) for schema in PROFILE_SCHEMAS.values()
)


@dataclass
class ProfileEncoderConfig:
    """Architecture settings for the profile encoder and frozen decoder."""

    kind: str = "scratch"
    hidden_dim: int = 256
    depth: int = 4
    num_attention_heads: int = 8
    feedforward_dim: int = 1024
    dropout: float = 0.1
    activation: str = "gelu"
    layer_norm_eps: float = 1e-5
    norm_first: bool = True
    max_position_embeddings: int = 256
    freeze_embedding: bool = True
    decoder_is_causal: bool = False
    repository: str = MODERNBERT_REPOSITORY
    revision: str = MODERNBERT_REVISION
    pretrained: bool = False
    pooling: str = "mean"

    def validate(self) -> None:
        if self.kind not in {"scratch", "modernbert"}:
            raise ValueError("kind must be 'scratch' or 'modernbert'")
        for name in (
            "hidden_dim",
            "depth",
            "num_attention_heads",
            "feedforward_dim",
            "max_position_embeddings",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_dim % self.num_attention_heads:
            raise ValueError(
                "hidden_dim must be divisible by num_attention_heads"
            )

        self.dropout = float(self.dropout)
        if not math.isfinite(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be finite and in [0, 1)")
        if self.activation not in {"gelu", "relu"}:
            raise ValueError("activation must be either 'gelu' or 'relu'")
        self.layer_norm_eps = float(self.layer_norm_eps)
        if not math.isfinite(self.layer_norm_eps) or self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be finite and positive")
        if not isinstance(self.norm_first, bool):
            raise ValueError("norm_first must be a boolean")
        if not isinstance(self.freeze_embedding, bool):
            raise ValueError("freeze_embedding must be a boolean")
        if not self.freeze_embedding:
            raise ValueError(
                "freeze_embedding must be true for the frozen profile decoder"
            )
        if not isinstance(self.decoder_is_causal, bool):
            raise ValueError("decoder_is_causal must be a boolean")
        if not isinstance(self.pretrained, bool):
            raise ValueError("pretrained must be a boolean")
        if self.kind == "modernbert":
            if self.hidden_dim != MODERNBERT_HIDDEN_SIZE:
                raise ValueError(
                    "ModernBERT-base hidden_dim must be "
                    f"{MODERNBERT_HIDDEN_SIZE}"
                )
            if self.repository != MODERNBERT_REPOSITORY:
                raise ValueError(
                    "ModernBERT repository must match the pinned campaign model"
                )
            if self.revision != MODERNBERT_REVISION:
                raise ValueError(
                    "ModernBERT revision must match the pinned immutable snapshot"
                )
            if self.pooling not in {"mean", "windowed_mean"}:
                raise ValueError(
                    "modernbert pooling must be 'mean' or 'windowed_mean'"
                )


@dataclass
class DecoderLoRAConfig:
    """Native FP32 LoRA topology for the frozen Qwen decoder."""

    rank: int = 0
    alpha: float = 8.0
    dropout: float = 0.0
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    def validate(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise ValueError("rank must be a non-negative integer")
        if self.rank < 0:
            raise ValueError("rank must be a non-negative integer")
        self.alpha = float(self.alpha)
        self.dropout = float(self.dropout)
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if self.dropout != 0.0:
            raise ValueError("decoder LoRA dropout must be zero")
        self.targets = tuple(self.targets)
        if self.targets != ("q_proj", "k_proj", "v_proj", "o_proj"):
            raise ValueError("decoder LoRA targets must be q/k/v/o projections")


@dataclass
class TrainableComponentsConfig:
    """Trainability selection for profile-conditioned ReGen."""

    components: tuple[str, ...] = ("loras", "copy_gate", "frame_expand")

    def validate(self) -> None:
        self.components = tuple(self.components)
        allowed = {
            "encoder",
            "posterior",
            "projector",
            "loras",
            "fresh_loras",
            "full_decoder",
            "copy_gate",
            "frame_expand",
        }
        unknown = sorted(set(self.components) - allowed)
        if unknown:
            raise ValueError(f"Unknown trainable components: {unknown}")
        if len(set(self.components)) != len(self.components):
            raise ValueError("trainable components must not contain duplicates")
        # Each of the three decoder treatments claims the same weights:
        # ``loras`` keeps training the imported adapters, ``fresh_loras`` folds
        # them into the base and starts new ones, ``full_decoder`` folds them in
        # and trains everything.
        decoder = sorted({"loras", "fresh_loras", "full_decoder"} & set(self.components))
        if len(decoder) > 1:
            raise ValueError(f"decoder treatments are mutually exclusive: {decoder}")


@dataclass
class ProfileProjectorConfig:
    """Settings for projecting encoder states into an LLM embedding space."""

    intermediate_dim: int = 1024
    rms_norm_eps: float = 1e-6
    alpha_init: float | None = None

    def validate(self) -> None:
        if (
            isinstance(self.intermediate_dim, bool)
            or not isinstance(self.intermediate_dim, int)
            or self.intermediate_dim <= 0
        ):
            raise ValueError("intermediate_dim must be a positive integer")

        self.rms_norm_eps = float(self.rms_norm_eps)
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be finite and positive")

        if self.alpha_init is not None:
            if isinstance(self.alpha_init, bool):
                raise ValueError("alpha_init must be null or a positive finite number")
            self.alpha_init = float(self.alpha_init)
            if not math.isfinite(self.alpha_init) or self.alpha_init <= 0:
                raise ValueError("alpha_init must be null or a positive finite number")


@dataclass
class ProfileVAEConfig:
    """Diagonal-Gaussian posterior settings for profile reconstruction."""

    intermediate_dim: int = 1024
    log_variance_init: float = -10.0
    min_log_variance: float = -30.0
    max_log_variance: float = 20.0

    def validate(self) -> None:
        if (
            isinstance(self.intermediate_dim, bool)
            or not isinstance(self.intermediate_dim, int)
            or self.intermediate_dim <= 0
        ):
            raise ValueError("intermediate_dim must be a positive integer")
        for name in (
            "log_variance_init",
            "min_log_variance",
            "max_log_variance",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            setattr(self, name, value)
        if self.min_log_variance >= self.max_log_variance:
            raise ValueError(
                "min_log_variance must be smaller than max_log_variance"
            )
        if not (
            self.min_log_variance
            <= self.log_variance_init
            <= self.max_log_variance
        ):
            raise ValueError(
                "log_variance_init must lie within the configured clamp"
            )


@dataclass
class ProfileDDIMConfig:
    """Native posterior-space conditional diffusion topology."""

    latent_dim: int = 768
    latent_slots: int = 1
    model_width: int = 1024
    depth: int = 8
    timestep_embedding_dim: int = 256
    layout_fields: int = 20
    diffusion_steps: int = 1000
    schedule: str = "cosine"
    prediction_type: str = "v_prediction"
    ddim_sampling_steps: int = 50
    ddim_eta: float = 0.0

    def validate(self) -> None:
        for name in (
            "latent_dim",
            "latent_slots",
            "model_width",
            "depth",
            "timestep_embedding_dim",
            "layout_fields",
            "diffusion_steps",
            "ddim_sampling_steps",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.timestep_embedding_dim % 2:
            raise ValueError("timestep_embedding_dim must be even")
        if self.layout_fields not in KNOWN_PROFILE_SCHEMA_SIZES:
            known = ", ".join(str(size) for size in sorted(KNOWN_PROFILE_SCHEMA_SIZES))
            raise ValueError(
                "profile DDIM layout_fields must match a registered profile "
                f"schema ({known} fields); got {self.layout_fields}"
            )
        if self.ddim_sampling_steps > self.diffusion_steps:
            raise ValueError("ddim_sampling_steps cannot exceed diffusion_steps")
        if self.schedule != "cosine":
            raise ValueError("profile DDIM requires the cosine schedule")
        if self.prediction_type != "v_prediction":
            raise ValueError("profile DDIM requires v_prediction")
        self.ddim_eta = float(self.ddim_eta)
        if self.ddim_eta != 0.0:
            raise ValueError("deterministic profile DDIM requires ddim_eta=0")


@dataclass
class TextModelArguments:
    """Text architecture, pretrained model, and optional fine-tuned state."""

    model_name_or_path: str | None = None
    revision: str | None = None
    llm_name: str | None = None
    pretrained_ckpt_path: str | None = None
    initialization_ckpt_path: str | None = None
    vae_checkpoint_path: str | None = None
    deterministic_checkpoint_path: str | None = None
    trust_remote_code: bool = False
    attn_implementation: str = "sdpa"
    # CTC frames per source token. The backbone runs at one position per
    # token; frame_expand turns each token state into this many frames, and a
    # replacement is decoded with PAD-blank CTC from its span's frames, so it
    # may be up to this many times longer than the span. The caches are built
    # to the same bound.
    upsample_factor: int = 2

    def validate(self) -> None:
        if not self.model_name_or_path:
            raise ValueError("model_name_or_path must be configured")
        if not self.llm_name:
            raise ValueError("llm_name must be configured")
        if self.attn_implementation != "sdpa":
            raise ValueError("Standalone Edit ReGen requires native SDPA")
        self.validate_upsample_factor()

    def validate_upsample_factor(self) -> None:
        if isinstance(self.upsample_factor, bool) or int(self.upsample_factor) < 1:
            raise ValueError("upsample_factor must be a positive integer")
        self.upsample_factor = int(self.upsample_factor)


@dataclass
class TextDataArguments:
    """Dataset selection shared by training and evaluation."""

    tasks: str | list[str] | None = None
    num_samples: int | None = None
    eval_tasks: str | list[str] | None = None
    eval_num_samples: int | None = None
    is_test: bool = False
    pack_conversations: bool = False
    # Profile reconstruction collates onto a sampled shared canvas whenever a
    # maximum canvas width is configured.
    canvas_max_length: int | None = None
    canvas_padding_multiple: int = 8
    full_canvas_probability: float = 0.15

    def validate(self) -> None:
        if isinstance(self.tasks, str):
            if not self.tasks.strip():
                raise ValueError("data_args.tasks must contain at least one task")
        elif isinstance(self.tasks, list):
            if not self.tasks or any(
                not isinstance(task, str) or not task.strip() for task in self.tasks
            ):
                raise ValueError("data_args.tasks must contain non-empty task names")
        else:
            raise ValueError("data_args.tasks must be a task name or list of names")
        if self.num_samples is not None:
            if isinstance(self.num_samples, bool) or int(self.num_samples) < 0:
                raise ValueError("num_samples must be a non-negative integer")
            self.num_samples = int(self.num_samples)
        if self.eval_tasks is not None:
            if isinstance(self.eval_tasks, str):
                if not self.eval_tasks.strip():
                    raise ValueError("eval_tasks must contain at least one task")
            elif isinstance(self.eval_tasks, list):
                if not self.eval_tasks or any(
                    not isinstance(task, str) or not task.strip()
                    for task in self.eval_tasks
                ):
                    raise ValueError("eval_tasks must contain non-empty task names")
            else:
                raise ValueError("eval_tasks must be a task name or list of names")
        if self.eval_num_samples is not None:
            if (
                isinstance(self.eval_num_samples, bool)
                or int(self.eval_num_samples) <= 0
            ):
                raise ValueError("eval_num_samples must be a positive integer")
            self.eval_num_samples = int(self.eval_num_samples)
        if self.pack_conversations:
            raise ValueError("Standalone Edit ReGen supports unpacked text only")
        self.validate_sampled_canvas()

    def validate_sampled_canvas(self) -> None:
        """Validate the optional sampled-canvas profile collation settings."""
        if self.canvas_max_length is not None:
            if (
                isinstance(self.canvas_max_length, bool)
                or int(self.canvas_max_length) <= 0
            ):
                raise ValueError("canvas_max_length must be a positive integer")
            self.canvas_max_length = int(self.canvas_max_length)
        if (
            isinstance(self.canvas_padding_multiple, bool)
            or int(self.canvas_padding_multiple) not in {8, 16}
        ):
            raise ValueError("canvas_padding_multiple must be either 8 or 16")
        self.canvas_padding_multiple = int(self.canvas_padding_multiple)
        self.full_canvas_probability = float(self.full_canvas_probability)
        if not math.isfinite(self.full_canvas_probability) or not (
            0.1 <= self.full_canvas_probability <= 0.2
        ):
            raise ValueError("full_canvas_probability must be between 0.1 and 0.2")


@dataclass
class TextTrainingArguments(HFTrainingArguments):
    """Hugging Face training arguments plus project-specific settings."""

    optim: str = "adamw_torch_fused"
    remove_unused_columns: bool = False
    cache_dir: str | None = None
    trainer_class: str = "auto"
    global_train_batch_size: int | None = None
    lambda_copy: float = 1.0
    lambda_edit: float = 1.0
    lambda_token: float = 1.0
    # ReGen: the in-loop validation -- `detection` scores the gate on the
    # AI4Privacy benchmark and selects the checkpoint; `warmup` scores gold-span
    # replacement per field on the paired validation split (the replacement
    # warmup, whose gate is frozen) -- and its cadence and sample count.
    replacement_validation: str = "detection"
    replacement_eval_steps: int = 100
    replacement_eval_samples: int = 512
    # Mined format inventories the warmup validation scores identifier values
    # against (the union, since the pairs draw from both pool subsets).
    replacement_format_inventories: list[str] | None = None
    # How the CTC term is averaged: over the batch's replacement target tokens
    # (ReGen and the warmup) or over its profiles (the CTC reconstruction
    # presets, whose objective is the CE VAE's per-profile ELBO with the
    # token-summed NLL replaced by the profile's summed span CTC).
    replacement_loss_reduction: str = "target_tokens"
    prediction_logging_steps: int | None = None
    encoder_learning_rate: float | None = None
    encoder_weight_decay: float = 0.01
    projector_learning_rate: float | None = None
    decoder_lora_learning_rate: float = 3e-4
    decoder_lora_weight_decay: float = 0.01
    copy_gate_learning_rate: float | None = None
    copy_gate_weight_decay: float = 0.0
    frame_expand_learning_rate: float | None = None
    frame_expand_weight_decay: float = 0.0
    full_decoder_learning_rate: float | None = None
    full_decoder_weight_decay: float = 0.01
    posterior_learning_rate: float = 1.0e-4
    posterior_weight_decay: float = 0.01
    vae_kl_warmup_ratio: float = 0.1
    vae_kl_beta_max: float = 0.001
    ddim_decode_logging_steps: int = 100
    ddim_decode_samples: int = 10
    ddim_format_samples: int = 100
    ddim_format_inventories: list[str] | None = None
    ddim_monitor_cohort_seed: int = 2137
    ddim_monitor_noise_seed: int = 7331
    ddim_validation_seed: int = 9173
    ddim_validation_samples: int = 512
    ddim_sliced_wasserstein_projections: int = 128
    # Profile LM: the in-loop sampling validation. Held-out loss comes from the
    # ordinary HF eval loop; these knobs drive the generation cohort that is
    # scored for validity, diversity and memorization, and the reference cohort
    # every one of those rates is reported next to.
    generation_eval_steps: int = 1000
    generation_eval_samples: int = 512
    generation_reference_samples: int = 20000
    generation_max_new_tokens: int = 384
    generation_temperature: float = 1.0
    generation_top_p: float = 1.0
    generation_top_k: int = 0
    generation_seed: int = 7919
    generation_format_inventories: list[str] | None = None

    def validate_regen_loss_weights(self) -> None:
        for name in ("lambda_copy", "lambda_edit", "lambda_token"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, value)

    def validate_prediction_logging(self) -> None:
        """Validate the optional optimizer-step cadence for prediction tables."""
        steps = self.prediction_logging_steps
        if steps is None:
            return
        if isinstance(steps, bool) or int(steps) <= 0:
            raise ValueError("prediction_logging_steps must be a positive integer")
        self.prediction_logging_steps = int(steps)

    def validate_profile_lm_generation(self) -> None:
        """Validate the profile LM's in-loop sampling knobs."""
        for name in (
            "generation_eval_steps",
            "generation_eval_samples",
            "generation_reference_samples",
            "generation_max_new_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, int(value))
        temperature = float(self.generation_temperature)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("generation_temperature must be finite and positive")
        self.generation_temperature = temperature
        top_p = float(self.generation_top_p)
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("generation_top_p must lie in (0, 1]")
        self.generation_top_p = top_p
        # 0 disables the cut, which is what pure sampling wants: diversity and
        # marginal fidelity are only meaningful at the learned distribution.
        top_k = self.generation_top_k
        if isinstance(top_k, bool) or int(top_k) < 0:
            raise ValueError("generation_top_k must be a non-negative integer")
        self.generation_top_k = int(top_k)
        if isinstance(self.generation_seed, bool):
            raise ValueError("generation_seed must be an integer")
        self.generation_seed = int(self.generation_seed)
        if self.generation_format_inventories is not None:
            paths = self.generation_format_inventories
            if isinstance(paths, (str, bytes)) or not all(
                isinstance(path, str) and path.strip() for path in paths
            ):
                raise ValueError(
                    "generation_format_inventories must be a list of non-empty paths"
                )
            self.generation_format_inventories = [str(path) for path in paths]

    def resolve_gradient_accumulation(self, world_size: int | None = None) -> None:
        """Derive accumulation from the configured effective global batch."""
        import os

        if self.global_train_batch_size is None:
            return
        target = self.global_train_batch_size
        if isinstance(target, bool) or int(target) <= 0:
            raise ValueError("global_train_batch_size must be a positive integer")
        target = int(target)
        if world_size is None:
            try:
                world_size = int(os.environ.get("WORLD_SIZE", "1"))
            except ValueError as error:
                raise ValueError("WORLD_SIZE must be a positive integer") from error
        if world_size <= 0:
            raise ValueError("WORLD_SIZE must be a positive integer")
        micro_batch = int(self.per_device_train_batch_size) * world_size
        if target % micro_batch:
            raise ValueError(
                "global_train_batch_size must be divisible by "
                "per_device_train_batch_size * WORLD_SIZE; "
                f"got {target} and {micro_batch}"
            )
        self.global_train_batch_size = target
        self.gradient_accumulation_steps = target // micro_batch

    def validate_text(self) -> None:
        if self.trainer_class not in {
            "auto",
            "Trainer",
            "ReGenTrainer",
            "ProfileEncodingTrainer",
            "VAEProfileEncodingTrainer",
            "ProfileConditionedReGenTrainer",
            "VAEProfileDDIMTrainer",
            "DeterministicProfileDDIMTrainer",
            "ProfileLMTrainer",
        }:
            raise ValueError(f"Unknown trainer_class={self.trainer_class!r}")
        self.validate_regen_loss_weights()
        self.validate_prediction_logging()
        for name in ("replacement_eval_steps", "replacement_eval_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, int(value))
        if self.replacement_validation not in {"detection", "warmup"}:
            raise ValueError(
                "replacement_validation must be 'detection' or 'warmup'; "
                f"got {self.replacement_validation!r}"
            )
        if self.replacement_loss_reduction not in {"target_tokens", "profiles"}:
            raise ValueError(
                "replacement_loss_reduction must be 'target_tokens' or 'profiles'; "
                f"got {self.replacement_loss_reduction!r}"
            )
        if self.replacement_format_inventories is not None:
            paths = self.replacement_format_inventories
            if isinstance(paths, (str, bytes)) or not all(
                isinstance(path, str) and path.strip() for path in paths
            ):
                raise ValueError(
                    "replacement_format_inventories must be a list of non-empty paths"
                )
            self.replacement_format_inventories = [str(path) for path in paths]
        self.resolve_gradient_accumulation()
        for name in (
            "encoder_weight_decay",
            "decoder_lora_weight_decay",
            "copy_gate_weight_decay",
            "frame_expand_weight_decay",
            "full_decoder_weight_decay",
            "posterior_weight_decay",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, value)
        self.vae_kl_warmup_ratio = float(self.vae_kl_warmup_ratio)
        if (
            not math.isfinite(self.vae_kl_warmup_ratio)
            or not 0.0 < self.vae_kl_warmup_ratio <= 1.0
        ):
            raise ValueError("vae_kl_warmup_ratio must be finite and in (0, 1]")
        self.vae_kl_beta_max = float(self.vae_kl_beta_max)
        if not math.isfinite(self.vae_kl_beta_max) or self.vae_kl_beta_max < 0:
            raise ValueError("vae_kl_beta_max must be finite and non-negative")
        for name in (
            "ddim_decode_logging_steps",
            "ddim_decode_samples",
            "ddim_format_samples",
            "ddim_validation_samples",
            "ddim_sliced_wasserstein_projections",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, int(value))
        for name in (
            "ddim_monitor_cohort_seed",
            "ddim_monitor_noise_seed",
            "ddim_validation_seed",
        ):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
            setattr(self, name, int(value))
        if self.ddim_format_samples < self.ddim_decode_samples:
            raise ValueError(
                "ddim_format_samples must be at least ddim_decode_samples: the "
                "W&B table shows the first ddim_decode_samples of the scored cohort"
            )
        if self.ddim_format_inventories is not None:
            paths = self.ddim_format_inventories
            if isinstance(paths, (str, bytes)) or not all(
                isinstance(path, str) and path.strip() for path in paths
            ):
                raise ValueError(
                    "ddim_format_inventories must be a list of non-empty paths"
                )
            self.ddim_format_inventories = [str(path) for path in paths]
        self.validate_profile_lm_generation()
        for name in (
            "encoder_learning_rate",
            "projector_learning_rate",
            "decoder_lora_learning_rate",
            "copy_gate_learning_rate",
            "frame_expand_learning_rate",
            "full_decoder_learning_rate",
            "posterior_learning_rate",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, value)
