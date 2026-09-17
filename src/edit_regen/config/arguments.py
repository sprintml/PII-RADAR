"""Hydra-composed arguments shared by Edit ReGen commands."""

from ._argument_constants import (
    CONFIG_DIR,
    MODERNBERT_HIDDEN_SIZE,
    MODERNBERT_REPOSITORY,
    MODERNBERT_REVISION,
    PROJECT_ROOT,
    QWEN_REPOSITORY,
    QWEN_REVISION,
    SMOLLM_REPOSITORY,
    SMOLLM_REVISION,
)
from ._argument_helpers import (
    OPTIONAL_COMPONENT_SECTIONS,
    ROOT_KEYS,
    SECTION_SCHEMAS,
    args_from_config,
    component_configs_from_config,
    decoder_lora_config_from_config,
    profile_ddim_config_from_config,
    profile_encoder_config_from_config,
    profile_projector_config_from_config,
    profile_vae_config_from_config,
    trainable_components_config_from_config,
)
from ._argument_io import parse_args, save_args
from ._argument_parsing import compose_config, config_to_dict, experiment_name
from ._argument_types import (
    DecoderLoRAConfig,
    ProfileDDIMConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileVAEConfig,
    TextDataArguments,
    TextModelArguments,
    TextTrainingArguments,
    TrainableComponentsConfig,
)
from ._run_config import (
    RESOLVED_CONFIG_FILENAME,
    run_config_path,
    with_run_model_config,
)

ModelArguments = TextModelArguments
DataArguments = TextDataArguments
TrainingArguments = TextTrainingArguments

__all__ = [
    "OPTIONAL_COMPONENT_SECTIONS",
    "RESOLVED_CONFIG_FILENAME",
    "ROOT_KEYS",
    "SECTION_SCHEMAS",
    "DataArguments",
    "DecoderLoRAConfig",
    "ProfileDDIMConfig",
    "ModelArguments",
    "ProfileEncoderConfig",
    "ProfileProjectorConfig",
    "ProfileVAEConfig",
    "TextDataArguments",
    "TextModelArguments",
    "TextTrainingArguments",
    "TrainableComponentsConfig",
    "TrainingArguments",
    "PROJECT_ROOT",
    "CONFIG_DIR",
    "MODERNBERT_REPOSITORY",
    "MODERNBERT_REVISION",
    "MODERNBERT_HIDDEN_SIZE",
    "QWEN_REPOSITORY",
    "QWEN_REVISION",
    "SMOLLM_REPOSITORY",
    "SMOLLM_REVISION",
    "args_from_config",
    "component_configs_from_config",
    "compose_config",
    "config_to_dict",
    "decoder_lora_config_from_config",
    "profile_ddim_config_from_config",
    "experiment_name",
    "parse_args",
    "profile_encoder_config_from_config",
    "profile_projector_config_from_config",
    "profile_vae_config_from_config",
    "run_config_path",
    "trainable_components_config_from_config",
    "save_args",
    "with_run_model_config",
]
