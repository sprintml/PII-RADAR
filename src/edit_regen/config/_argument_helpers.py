"""Helper functions for validating and materializing Edit ReGen arguments."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from typing import Any
from collections.abc import Sequence

from omegaconf import DictConfig

from ._argument_parsing import config_to_dict
from ._argument_types import (
    DecoderLoRAConfig,
    ProfileDDIMConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileQFormerConfig,
    ProfileVAEConfig,
    TextDataArguments,
    TextModelArguments,
    TextTrainingArguments,
    TrainableComponentsConfig,
)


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


def profile_qformer_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileQFormerConfig | None:
    """Return the optional, strictly validated profile Q-Former config."""
    payload = config_to_dict(config)
    if "profile_qformer" not in payload:
        return None
    values = _validated_component(payload, "profile_qformer", ProfileQFormerConfig)
    qformer_config = ProfileQFormerConfig(**values)
    qformer_config.validate()
    return qformer_config


def profile_vae_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileVAEConfig | None:
    """Return the optional, strictly validated profile-VAE config."""
    payload = config_to_dict(config)
    if "profile_vae" not in payload:
        return None
    values = _validated_component(payload, "profile_vae", ProfileVAEConfig)
    vae_config = ProfileVAEConfig(**values)
    vae_config.validate()
    return vae_config


def profile_ddim_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileDDIMConfig | None:
    """Return the optional, strictly validated posterior-DDIM config."""
    payload = config_to_dict(config)
    if "profile_ddim" not in payload:
        return None
    values = _validated_component(payload, "profile_ddim", ProfileDDIMConfig)
    ddim_config = ProfileDDIMConfig(**values)
    ddim_config.validate()
    return ddim_config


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
        elif llm_name == "vae_profile_ddim":
            training_args.trainer_class = "VAEProfileDDIMTrainer"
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
    from ._argument_parsing import compose_config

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
    training_values = _validated_component(payload, "recipe", TextTrainingArguments)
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
