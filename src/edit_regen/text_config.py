"""Standalone configuration for text-only Edit ReGen training."""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Sequence

import transformers
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG_DIR = PROJECT_ROOT / "config" / "models"
_MODEL_MAX_LENGTH_SENTINEL = 1_000_000
_DEFAULT_MODEL_MAX_LENGTH = 4096


@dataclass
class GeneralArguments:
    """Arguments selecting one named YAML model configuration."""

    config: str | None = None
    method: str | None = None
    output_hidden_states: bool = False


@dataclass
class TextModelArguments:
    """Text model selection and optional fine-tuned state."""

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
    """Dataset selection shared by training and legacy AR inference."""

    tasks: str | None = None
    num_samples: int | None = None
    is_test: bool = False
    pack_conversations: bool = False
    reference_idx: int | None = None

    def validate(self) -> None:
        if not isinstance(self.tasks, str) or not self.tasks.strip():
            raise ValueError("data_args.tasks must contain at least one task")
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
    """Hugging Face training arguments plus ReGen-specific loss weights."""

    optim: str = "adamw_torch"
    remove_unused_columns: bool = False
    cache_dir: str | None = None
    model_max_length: int = _DEFAULT_MODEL_MAX_LENGTH
    trainer_class: str = "Trainer"
    lambda_copy: float = 1.0
    lambda_edit: float = 1.0
    lambda_token: float = 1.0

    def validate_regen_loss_weights(self) -> None:
        for name in ("lambda_copy", "lambda_edit", "lambda_token"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, value)

    def validate_text(self) -> None:
        if self.model_max_length <= 0:
            raise ValueError("model_max_length must be positive")
        if self.trainer_class not in {"Trainer", "ReGenTrainer"}:
            raise ValueError(f"Unknown trainer_class={self.trainer_class!r}")
        self.validate_regen_loss_weights()


GeneralArgs = GeneralArguments
ModelArguments = TextModelArguments
DataArguments = TextDataArguments
TrainingArguments = TextTrainingArguments


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except FileNotFoundError as error:
        raise KeyError(f"Configuration file not found: {path}") from error
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return loaded


def load_model_configs(config_dir: Path = MODEL_CONFIG_DIR) -> dict[str, dict]:
    """Load model YAMLs, rejecting duplicate method stems."""
    loaded: dict[str, dict] = {}
    for path in sorted(config_dir.glob("*.yaml")):
        method = path.stem
        if method in loaded:
            raise ValueError(f"Duplicate model method {method!r}")
        loaded[method] = _load_yaml(path)
    return loaded


def _deep_merge(parent: Mapping[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(parent))
    for key, value in child.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_named_config(
    method: str,
    config_name: str,
    model_configs: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve a named config and optional local ``defaults`` inheritance."""
    all_configs = load_model_configs() if model_configs is None else model_configs
    if method not in all_configs:
        raise KeyError(f"Unknown config method {method!r}")
    method_config = all_configs[method]
    if config_name not in method_config or config_name == "defaults":
        raise KeyError(f"Unknown config {config_name!r} for method {method!r}")
    selected = method_config[config_name]
    if not isinstance(selected, Mapping):
        raise ValueError(f"Config {method}/{config_name} must be a mapping")
    selected = copy.deepcopy(dict(selected))
    default_name = selected.pop("default", None)
    if default_name is not None:
        defaults = method_config.get("defaults")
        if not isinstance(defaults, Mapping) or default_name not in defaults:
            raise KeyError(f"Unknown default {default_name!r} for method {method!r}")
        selected = _deep_merge(defaults[default_name], selected)
    return selected


def _field_names(instance: object) -> set[str]:
    return {item.name for item in fields(instance) if item.init}


def _apply_section(instance: object, values: Any, explicit: set[str]) -> None:
    if values is None:
        return
    if not isinstance(values, Mapping):
        raise ValueError("Config argument sections must be mappings")
    valid_names = _field_names(instance)
    unknown = sorted(set(values) - valid_names)
    if unknown:
        raise ValueError(
            f"Unknown {type(instance).__name__} configuration keys: {unknown}"
        )
    for name, value in values.items():
        if name not in explicit:
            setattr(instance, name, value)


def _explicit_cli_fields(parser: transformers.HfArgumentParser, argv: Sequence[str]) -> set[str]:
    option_to_dest = {
        option: action.dest
        for action in parser._actions
        for option in action.option_strings
    }
    explicit: set[str] = set()
    for token in argv:
        destination = option_to_dest.get(token.split("=", 1)[0])
        if destination:
            explicit.add(destination)
    return explicit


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


def baseline_instances() -> tuple[
    TextModelArguments, TextDataArguments, TextTrainingArguments
]:
    return TextModelArguments(), TextDataArguments(), TextTrainingArguments(output_dir="runs/tmp")


def _instances_from_config(
    method: str,
    config_name: str,
    *,
    explicit: set[str] | None = None,
    instances: tuple[
        TextModelArguments, TextDataArguments, TextTrainingArguments
    ] | None = None,
) -> tuple[TextModelArguments, TextDataArguments, TextTrainingArguments]:
    model_args, data_args, training_args = instances or baseline_instances()
    selected = resolve_named_config(method, config_name)
    explicit = explicit or set()
    valid_sections = {"model_args", "data_args", "training_args"}
    unknown_sections = sorted(set(selected) - valid_sections)
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {unknown_sections}")
    _apply_section(model_args, selected.get("model_args"), explicit)
    _apply_section(data_args, selected.get("data_args"), explicit)
    _apply_section(training_args, selected.get("training_args"), explicit)
    _validate_and_constrain(model_args, data_args, training_args)
    return model_args, data_args, training_args


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    save_config: bool = True,
) -> tuple[TextModelArguments, TextDataArguments, TextTrainingArguments]:
    """Parse YAML-backed arguments with explicit command-line values winning."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = transformers.HfArgumentParser(
        (GeneralArguments, TextModelArguments, TextDataArguments, TextTrainingArguments)
    )
    explicit = _explicit_cli_fields(parser, argv)
    general, model_args, data_args, training_args = parser.parse_args_into_dataclasses(
        args=argv
    )
    if not general.config:
        raise ValueError("Please provide --config")
    if not general.method:
        raise ValueError("Please provide --method")
    model_args, data_args, training_args = _instances_from_config(
        general.method,
        general.config,
        explicit=explicit,
        instances=(model_args, data_args, training_args),
    )
    if training_args.process_index == 0:
        print("model_args:", model_args)
        print("data_args:", data_args)
        print("training_args:", training_args)
        if save_config:
            save_args(model_args, data_args, training_args)
    return model_args, data_args, training_args


def args_from_config(
    method: str,
    config_name: str,
    **training_overrides: Any,
) -> tuple[TextModelArguments, TextDataArguments, TextTrainingArguments]:
    """Construct validated arguments from YAML without reading command-line state."""
    model_args, data_args, training_args = _instances_from_config(method, config_name)
    unknown = sorted(set(training_overrides) - _field_names(training_args))
    if unknown:
        raise ValueError(f"Unknown training overrides: {unknown}")
    for name, value in training_overrides.items():
        setattr(training_args, name, value)
    _validate_and_constrain(model_args, data_args, training_args)
    return model_args, data_args, training_args


def save_args(
    model_args: TextModelArguments,
    data_args: TextDataArguments,
    training_args: TextTrainingArguments,
) -> Path:
    """Write the fully resolved configuration beside Trainer state."""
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


configs = load_model_configs()
