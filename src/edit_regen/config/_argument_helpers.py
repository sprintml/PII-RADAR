"""Helper functions for validating and materializing Edit ReGen arguments."""

from __future__ import annotations

import difflib
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any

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

# Every config section the commands actually read, and the dataclass that
# defines its keys. Nothing else at the config root is consumed, so this table
# is also what rejects a mistyped or wrongly nested override.
SECTION_SCHEMAS: dict[str, type] = {
    "model.architecture": TextModelArguments,
    "model.backbone": TextModelArguments,
    "data": TextDataArguments,
    "trainer": TextTrainingArguments,
    "model.encoder": ProfileEncoderConfig,
    "model.qformer": ProfileQFormerConfig,
    "model.projector": ProfileProjectorConfig,
    "model.vae": ProfileVAEConfig,
    "model.ddim": ProfileDDIMConfig,
    "model.lora": DecoderLoRAConfig,
    "model.trainable": TrainableComponentsConfig,
}

# The optional model-component sections, mapped to the keyword argument the
# model factory expects. A section that is absent from the composed config means
# "this component is not part of the selected model".
OPTIONAL_COMPONENT_SECTIONS: dict[str, str] = {
    "model.encoder": "profile_encoder_config",
    "model.qformer": "profile_qformer_config",
    "model.projector": "profile_projector_config",
    "model.vae": "profile_vae_config",
    "model.ddim": "profile_ddim_config",
    "model.lora": "decoder_lora_config",
    "model.trainable": "trainable_components_config",
}

# Sections a command reads directly off the DictConfig, with no dataclass of
# their own. Their keys are therefore not checked against a schema.
UNSCHEMED_SECTIONS = frozenset(
    {
        "evaluation",
        "reconstruction_eval",
        "precompute",
        "precompute_profiles",
        "precompute_profile_conditioned",
    }
)

# Only the first segment of a section path can appear at the config root.
ROOT_KEYS = frozenset(
    {
        "experiment_name",
        *(section.split(".", 1)[0] for section in SECTION_SCHEMAS),
        *UNSCHEMED_SECTIONS,
    }
)


def _field_names(dataclass_type: type) -> set[str]:
    return {item.name for item in fields(dataclass_type) if item.init}


def _override_paths() -> dict[str, list[str]]:
    """Return every overridable ``section.field`` path, keyed by field name."""
    paths: dict[str, list[str]] = {}
    for section, dataclass_type in SECTION_SCHEMAS.items():
        for name in _field_names(dataclass_type):
            paths.setdefault(name, []).append(f"{section}.{name}")
    return paths


def _validate_root(payload: Mapping[str, Any]) -> None:
    """Reject root keys no command reads, suggesting the section they belong in.

    Hydra happily accepts ``num_train_epochs=5`` at the config root, where it is
    then silently ignored because only ``trainer.*`` is read. Catch that here and
    name the path the user meant.
    """
    unknown = sorted(set(payload) - ROOT_KEYS)
    if not unknown:
        return
    paths = _override_paths()
    messages = []
    for key in unknown:
        suggestions = paths.get(key)
        if suggestions is None:
            close = difflib.get_close_matches(key, paths, n=1, cutoff=0.7)
            suggestions = paths[close[0]] if close else None
        hint = (
            f" Did you mean {' or '.join(repr(item) for item in suggestions)}?"
            if suggestions
            else ""
        )
        messages.append(f"Unknown top-level config key {key!r}.{hint}")
    messages.append(
        "Top-level keys the commands read: " + ", ".join(sorted(ROOT_KEYS)) + "."
    )
    raise ValueError(" ".join(messages))


def _section(payload: Mapping[str, Any], path: str) -> Any | None:
    """Return the value at a dotted section path, or None if any level is absent."""
    node: Any = payload
    for part in path.split("."):
        if not isinstance(node, Mapping):
            return None
        node = node.get(part)
    return node


def _validated_component(
    payload: Mapping[str, Any],
    component_name: str,
    dataclass_type: type,
) -> dict[str, Any]:
    values = _section(payload, component_name)
    if not isinstance(values, Mapping):
        raise ValueError(f"{component_name} must be a mapping")
    values = {key: value for key, value in values.items() if key != "name"}
    unknown = sorted(set(values) - _field_names(dataclass_type))
    if unknown:
        raise ValueError(f"Unknown {component_name} keys: {unknown}")
    return dict(values)


def _component_from_payload(
    payload: Mapping[str, Any],
    section: str,
) -> Any | None:
    """Build one optional component, or None when the section is not selected."""
    if _section(payload, section) is None:
        return None
    dataclass_type = SECTION_SCHEMAS[section]
    component = dataclass_type(**_validated_component(payload, section, dataclass_type))
    component.validate()
    return component


def component_configs_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> dict[str, Any]:
    """Return every optional component config, keyed by model-factory argument.

    A component the selected model does not use maps to None.
    """
    payload = config_to_dict(config)
    return {
        argument: _component_from_payload(payload, section)
        for section, argument in OPTIONAL_COMPONENT_SECTIONS.items()
    }


def profile_encoder_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileEncoderConfig | None:
    """Return the optional, strictly validated profile-encoder config."""
    return _component_from_payload(config_to_dict(config), "model.encoder")


def profile_projector_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileProjectorConfig | None:
    """Return the optional, strictly validated profile-projector config."""
    return _component_from_payload(config_to_dict(config), "model.projector")


def profile_qformer_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileQFormerConfig | None:
    """Return the optional, strictly validated profile Q-Former config."""
    return _component_from_payload(config_to_dict(config), "model.qformer")


def profile_vae_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileVAEConfig | None:
    """Return the optional, strictly validated profile-VAE config."""
    return _component_from_payload(config_to_dict(config), "model.vae")


def profile_ddim_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> ProfileDDIMConfig | None:
    """Return the optional, strictly validated posterior-DDIM config."""
    return _component_from_payload(config_to_dict(config), "model.ddim")


def decoder_lora_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> DecoderLoRAConfig | None:
    """Return the optional, strictly validated decoder-LoRA config."""
    return _component_from_payload(config_to_dict(config), "model.lora")


def trainable_components_config_from_config(
    config: Mapping[str, Any] | DictConfig,
) -> TrainableComponentsConfig | None:
    """Return the optional profile-conditioned trainability selection."""
    return _component_from_payload(config_to_dict(config), "model.trainable")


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
        elif llm_name == "deterministic_profile_ddim":
            training_args.trainer_class = "DeterministicProfileDDIMTrainer"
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
    _validate_root(payload)
    model_values = _validated_component(
        payload, "model.architecture", TextModelArguments
    )
    model_values.update(
        _validated_component(payload, "model.backbone", TextModelArguments)
    )
    data_values = _validated_component(payload, "data", TextDataArguments)
    training_values = _validated_component(payload, "trainer", TextTrainingArguments)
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
