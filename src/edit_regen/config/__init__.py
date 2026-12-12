"""Configuration for Edit ReGen commands.

``arguments`` defines the validated argument dataclasses, ``loading`` composes a
Hydra config and builds them from it, ``run_config`` persists a run's config
and restores a checkpoint's model from it, and ``list_params`` lists every
overridable path (``python -m src.edit_regen.config.list_params``).
"""

from .arguments import (
    DecoderLoRAConfig,
    TextDataArguments,
    TextModelArguments,
    TextTrainingArguments,
    TrainableComponentsConfig,
)
from .loading import (
    args_from_config,
    component_configs_from_config,
    compose_config,
    config_to_dict,
    experiment_name,
)
from .run_config import (
    RESOLVED_CONFIG_FILENAME,
    hydra_task_overrides,
    parse_args,
    run_config_path,
    save_args,
    with_run_model_config,
)

# The name the dataset classes take their arguments under.
DataArguments = TextDataArguments

__all__ = [
    "RESOLVED_CONFIG_FILENAME",
    "DataArguments",
    "DecoderLoRAConfig",
    "TextDataArguments",
    "TextModelArguments",
    "TextTrainingArguments",
    "TrainableComponentsConfig",
    "args_from_config",
    "component_configs_from_config",
    "compose_config",
    "config_to_dict",
    "experiment_name",
    "hydra_task_overrides",
    "parse_args",
    "run_config_path",
    "save_args",
    "with_run_model_config",
]
