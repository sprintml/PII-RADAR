"""Hydra-composed arguments shared by Edit ReGen commands."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import transformers
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config" / "run"

MODERNBERT_REPOSITORY = "answerdotai/ModernBERT-base"
MODERNBERT_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
MODERNBERT_HIDDEN_SIZE = 768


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
            raise ValueError("kind must be either 'scratch' or 'modernbert'")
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
            if self.pooling != "mean":
                raise ValueError("ModernBERT pooling must be 'mean'")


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
        if self.rank not in {0, 8}:
            raise ValueError("campaign decoder LoRA rank must be zero or eight")
        if self.rank == 8 and self.alpha != 8.0:
            raise ValueError("rank-8 decoder LoRA must use alpha=8")


@dataclass
class TrainableComponentsConfig:
    """Trainability selection for profile-conditioned ReGen."""

    components: tuple[str, ...] = ("loras", "copy_gate")

    def validate(self) -> None:
        self.components = tuple(self.components)
        allowed = {
            "encoder",
            "projector",
            "loras",
            "full_decoder",
            "copy_gate",
        }
        unknown = sorted(set(self.components) - allowed)
        if unknown:
            raise ValueError(f"Unknown trainable components: {unknown}")
        if len(set(self.components)) != len(self.components):
            raise ValueError("trainable components must not contain duplicates")
        if "loras" in self.components and "full_decoder" in self.components:
            raise ValueError("loras and full_decoder are mutually exclusive")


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
class TextModelArguments:
    """Text architecture, pretrained model, and optional fine-tuned state."""

    model_name_or_path: str | None = None
    revision: str | None = None
    llm_name: str | None = None
    pretrained_ckpt_path: str | None = None
    initialization_ckpt_path: str | None = None
    trust_remote_code: bool = False
    attn_implementation: str = "sdpa"

    def validate(self) -> None:
        if not self.model_name_or_path:
            raise ValueError("model_name_or_path must be configured")
        if not self.llm_name:
            raise ValueError("llm_name must be configured")
        if self.attn_implementation != "sdpa":
            raise ValueError("Standalone Edit ReGen requires native SDPA")


@dataclass
class TextDataArguments:
    """Dataset selection shared by training and evaluation."""

    tasks: str | list[str] | None = None
    num_samples: int | None = None
    is_test: bool = False
    pack_conversations: bool = False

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
        if self.pack_conversations:
            raise ValueError("Standalone Edit ReGen supports unpacked text only")


@dataclass
class TextTrainingArguments(transformers.TrainingArguments):
    """Hugging Face training arguments plus project-specific settings."""

    optim: str = "adamw_torch_fused"
    remove_unused_columns: bool = False
    cache_dir: str | None = None
    trainer_class: str = "auto"
    global_train_batch_size: int | None = None
    lambda_copy: float = 1.0
    lambda_edit: float = 1.0
    lambda_token: float = 1.0
    prediction_logging_steps: int | None = None
    encoder_learning_rate: float | None = None
    encoder_weight_decay: float = 0.01
    projector_learning_rate: float | None = None
    decoder_lora_learning_rate: float = 3e-4
    decoder_lora_weight_decay: float = 0.01
    copy_gate_learning_rate: float | None = None
    copy_gate_weight_decay: float = 0.0
    full_decoder_learning_rate: float | None = None
    full_decoder_weight_decay: float = 0.01
    fixed_noise_stats_path: str | None = None
    fixed_noise_scale: float | None = None
    fixed_noise_ramp_steps: int = 284
    fixed_noise_checkpoint_era_lora: bool = True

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

    def resolve_gradient_accumulation(self, world_size: int | None = None) -> None:
        """Derive accumulation from the configured effective global batch."""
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
            "FixedNoiseProfileEncodingTrainer",
            "ProfileConditionedReGenTrainer",
        }:
            raise ValueError(f"Unknown trainer_class={self.trainer_class!r}")
        self.validate_regen_loss_weights()
        self.validate_prediction_logging()
        self.resolve_gradient_accumulation()
        for name in (
            "encoder_weight_decay",
            "decoder_lora_weight_decay",
            "copy_gate_weight_decay",
            "full_decoder_weight_decay",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, value)
        if self.trainer_class == "FixedNoiseProfileEncodingTrainer":
            if not self.fixed_noise_stats_path:
                raise ValueError(
                    "FixedNoiseProfileEncodingTrainer requires "
                    "fixed_noise_stats_path"
                )
            if self.fixed_noise_scale is None:
                raise ValueError(
                    "FixedNoiseProfileEncodingTrainer requires fixed_noise_scale"
                )
            self.fixed_noise_scale = float(self.fixed_noise_scale)
            if not math.isfinite(self.fixed_noise_scale) or self.fixed_noise_scale < 0:
                raise ValueError("fixed_noise_scale must be finite and non-negative")
            if (
                isinstance(self.fixed_noise_ramp_steps, bool)
                or int(self.fixed_noise_ramp_steps) < 2
            ):
                raise ValueError("fixed_noise_ramp_steps must be at least two")
            self.fixed_noise_ramp_steps = int(self.fixed_noise_ramp_steps)
            if not isinstance(self.fixed_noise_checkpoint_era_lora, bool):
                raise ValueError("fixed_noise_checkpoint_era_lora must be boolean")
        for name in (
            "encoder_learning_rate",
            "projector_learning_rate",
            "decoder_lora_learning_rate",
            "copy_gate_learning_rate",
            "full_decoder_learning_rate",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, value)


ModelArguments = TextModelArguments
DataArguments = TextDataArguments
TrainingArguments = TextTrainingArguments


def compose_config(
    config_name: str = "train",
    overrides: Sequence[str] = (),
    *,
    config_dir: Path = CONFIG_DIR,
) -> DictConfig:
    """Compose one root config with Hydra without changing the working directory."""
    config_dir = config_dir.resolve()
    with initialize_config_dir(
        config_dir=str(config_dir),
        job_name=f"edit_regen_{config_name}",
        version_base="1.3",
    ):
        config = compose(config_name=config_name, overrides=list(overrides))
    OmegaConf.resolve(config)
    return config


def config_to_dict(config: Mapping[str, Any] | DictConfig) -> dict[str, Any]:
    """Return a deeply resolved plain mapping for validation and serialization."""
    if isinstance(config, DictConfig):
        payload = OmegaConf.to_container(config, resolve=True)
    else:
        payload = OmegaConf.to_container(OmegaConf.create(config), resolve=True)
    if not isinstance(payload, dict):
        raise ValueError("The composed configuration must be a mapping")
    return payload


def experiment_name(config: Mapping[str, Any] | DictConfig) -> str:
    """Return the required stable name of a composed experiment."""
    name = config_to_dict(config).get("experiment_name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("The composed config must define experiment_name")
    return name


def _field_names(dataclass_type: type) -> set[str]:
    return {item.name for item in fields(dataclass_type) if item.init}


def _validated_component(
    payload: Mapping[str, Any],
    component_name: str,
    dataclass_type: type,
) -> dict[str, Any]:
    values = payload.get(component_name)
    if not isinstance(values, Mapping):
        raise ValueError(f"{component_name} must be a mapping")
    values = {key: value for key, value in values.items() if key != "name"}
    unknown = sorted(set(values) - _field_names(dataclass_type))
    if unknown:
        raise ValueError(f"Unknown {component_name} keys: {unknown}")
    return dict(values)


def profile_encoder_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileEncoderConfig | None:
    """Return the optional, strictly validated profile-encoder config."""
    payload = config_to_dict(config)
    if "profile_encoder" not in payload:
        return None
    values = _validated_component(
        payload,
        "profile_encoder",
        ProfileEncoderConfig,
    )
    encoder_config = ProfileEncoderConfig(**values)
    encoder_config.validate()
    return encoder_config


def profile_projector_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileProjectorConfig | None:
    """Return the optional, strictly validated profile-projector config."""
    payload = config_to_dict(config)
    if "profile_projector" not in payload:
        return None
    values = _validated_component(
        payload,
        "profile_projector",
        ProfileProjectorConfig,
    )
    projector_config = ProfileProjectorConfig(**values)
    projector_config.validate()
    return projector_config


def decoder_lora_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> DecoderLoRAConfig | None:
    """Return the optional, strictly validated decoder-LoRA config."""
    payload = config_to_dict(config)
    if "decoder_lora" not in payload:
        return None
    values = _validated_component(
        payload,
        "decoder_lora",
        DecoderLoRAConfig,
    )
    lora_config = DecoderLoRAConfig(**values)
    lora_config.validate()
    return lora_config


def trainable_components_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> TrainableComponentsConfig | None:
    """Return the optional profile-conditioned trainability selection."""
    payload = config_to_dict(config)
    if "trainable_components" not in payload:
        return None
    values = _validated_component(
        payload,
        "trainable_components",
        TrainableComponentsConfig,
    )
    selection = TrainableComponentsConfig(**values)
    selection.validate()
    return selection


def _validate_and_constrain(
    model_args: TextModelArguments,
    data_args: TextDataArguments,
    training_args: TextTrainingArguments,
) -> None:
    data_args.pack_conversations = False
    if training_args.trainer_class == "auto":
        llm_name = str(model_args.llm_name or "")
        if llm_name.startswith("profile_conditioned_regen_"):
            training_args.trainer_class = "ProfileConditionedReGenTrainer"
        elif llm_name.startswith("regen_"):
            training_args.trainer_class = "ReGenTrainer"
        elif llm_name.startswith("profile_encoding_"):
            training_args.trainer_class = "ProfileEncodingTrainer"
        else:
            training_args.trainer_class = "Trainer"
    model_args.validate()
    data_args.validate()
    training_args.validate_text()


def args_from_config(
    config: Mapping[str, Any] | DictConfig | None = None,
    *,
    config_name: str = "train",
    overrides: Sequence[str] = (),
    **training_overrides: Any,
) -> tuple[TextModelArguments, TextDataArguments, TextTrainingArguments]:
    """Construct validated dataclasses from a composed Hydra config."""
    if config is None:
        config = compose_config(config_name=config_name, overrides=overrides)
    elif overrides:
        raise ValueError("overrides cannot be combined with an existing config")
    payload = config_to_dict(config)
    model_values = _validated_component(
        payload, "architecture", TextModelArguments
    )
    model_values.update(
        _validated_component(payload, "backbone", TextModelArguments)
    )
    data_values = _validated_component(payload, "dataset", TextDataArguments)
    training_values = _validated_component(
        payload, "recipe", TextTrainingArguments
    )
    unknown_overrides = sorted(
        set(training_overrides) - _field_names(TextTrainingArguments)
    )
    if unknown_overrides:
        raise ValueError(f"Unknown training overrides: {unknown_overrides}")
    training_values.update(training_overrides)

    model_args = TextModelArguments(**model_values)
    data_args = TextDataArguments(**data_values)
    training_args = TextTrainingArguments(**training_values)
    _validate_and_constrain(model_args, data_args, training_args)
    return model_args, data_args, training_args


def parse_args(
    config: Mapping[str, Any] | DictConfig,
    *,
    save_config: bool = True,
) -> tuple[TextModelArguments, TextDataArguments, TextTrainingArguments]:
    """Validate a Hydra-composed command config and persist its resolved form."""
    model_args, data_args, training_args = args_from_config(config)
    if training_args.process_index == 0:
        print(f"experiment: {experiment_name(config)}")
        print("model_args:", model_args)
        print("data_args:", data_args)
        print("training_args:", training_args)
        if save_config:
            save_args(
                model_args,
                data_args,
                training_args,
                resolved_config=config,
            )
    return model_args, data_args, training_args


def save_args(
    model_args: TextModelArguments,
    data_args: TextDataArguments,
    training_args: TextTrainingArguments,
    *,
    resolved_config: Mapping[str, Any] | DictConfig | None = None,
) -> Path:
    """Write validated arguments and, when available, the composed Hydra config."""
    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "saved_config.json"
    payload = {
        "model_args": asdict(model_args),
        "data_args": asdict(data_args),
        "training_args": training_args.to_dict(),
    }
    temporary = output_path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, output_path)
    if resolved_config is not None:
        resolved_path = output_dir / "resolved_config.yaml"
        resolved_payload = config_to_dict(resolved_config)
        resolved_temporary = resolved_path.with_suffix(".yaml.tmp")
        OmegaConf.save(OmegaConf.create(resolved_payload), resolved_temporary)
        os.replace(resolved_temporary, resolved_path)
    return output_path
