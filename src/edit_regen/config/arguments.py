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
_MODEL_MAX_LENGTH_SENTINEL = 1_000_000
_DEFAULT_MODEL_MAX_LENGTH = 4096


@dataclass
class TextModelArguments:
    """Text architecture, pretrained model, and optional fine-tuned state."""

    model_name_or_path: str | None = None
    llm_name: str | None = None
    pretrained_ckpt_path: str | None = None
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
    reference_idx: int | None = None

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
        if self.reference_idx is not None:
            if isinstance(self.reference_idx, bool) or int(self.reference_idx) < 0:
                raise ValueError("reference_idx must be a non-negative integer")
            self.reference_idx = int(self.reference_idx)
        if self.pack_conversations:
            raise ValueError("Standalone Edit ReGen supports unpacked text only")


@dataclass
class TextTrainingArguments(transformers.TrainingArguments):
    """Hugging Face training arguments plus project-specific settings."""

    optim: str = "adamw_torch_fused"
    remove_unused_columns: bool = False
    cache_dir: str | None = None
    model_max_length: int = _DEFAULT_MODEL_MAX_LENGTH
    trainer_class: str = "Trainer"
    global_train_batch_size: int | None = None
    lambda_copy: float = 1.0
    lambda_edit: float = 1.0
    lambda_token: float = 1.0
    prediction_logging_steps: int | None = None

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
        if self.model_max_length <= 0:
            raise ValueError("model_max_length must be positive")
        if self.trainer_class not in {"Trainer", "ReGenTrainer"}:
            raise ValueError(f"Unknown trainer_class={self.trainer_class!r}")
        self.validate_regen_loss_weights()
        self.validate_prediction_logging()
        self.resolve_gradient_accumulation()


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


def _validate_and_constrain(
    model_args: TextModelArguments,
    data_args: TextDataArguments,
    training_args: TextTrainingArguments,
) -> None:
    data_args.pack_conversations = False
    training_args.trainer_class = (
        "ReGenTrainer"
        if str(model_args.llm_name or "").startswith("regen_")
        else "Trainer"
    )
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


def _coerce_max_length(value: Any | None) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        length = int(value)
    except (TypeError, ValueError):
        return None
    if length <= 0 or length >= _MODEL_MAX_LENGTH_SENTINEL:
        return None
    return length


def infer_model_max_length(
    model: Any,
    tokenizer: Any | None = None,
    requested_length: int | None = None,
    fallback_length: int = _DEFAULT_MODEL_MAX_LENGTH,
    default_requested_length: int | None = None,
) -> int:
    """Resolve the safest finite limit advertised by the model/tokenizer."""
    config = getattr(model, "config", None)
    if config is None:
        config = getattr(getattr(model, "module", None), "config", None)
    candidates = []
    if config is not None:
        for key in ("max_position_embeddings", "n_positions", "seq_length", "n_ctx"):
            candidate = _coerce_max_length(getattr(config, key, None))
            if candidate is not None:
                candidates.append(candidate)
    if tokenizer is not None:
        candidate = _coerce_max_length(getattr(tokenizer, "model_max_length", None))
        if candidate is not None:
            candidates.append(candidate)
    inferred = min(candidates) if candidates else None
    requested = _coerce_max_length(requested_length)
    if default_requested_length is not None and requested == default_requested_length:
        requested = None
    if requested is None:
        return inferred or int(fallback_length)
    return min(requested, inferred) if inferred is not None else requested
