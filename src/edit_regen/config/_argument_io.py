"""Argument orchestration and persistence helpers."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from collections.abc import Mapping
from typing import Any
from pathlib import Path

from omegaconf import DictConfig

from ._argument_parsing import config_to_dict
from ._argument_helpers import args_from_config
from ._argument_types import TextDataArguments, TextModelArguments, TextTrainingArguments
from ._run_config import RESOLVED_CONFIG_FILENAME


def parse_args(
    config: Mapping[str, Any] | DictConfig,
    *,
    save_config: bool = True,
) -> tuple[TextModelArguments, TextDataArguments, TextTrainingArguments]:
    """Validate a Hydra-composed command config and persist its resolved form."""
    from ._argument_parsing import experiment_name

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
        resolved_path = output_dir / RESOLVED_CONFIG_FILENAME
        resolved_payload = config_to_dict(resolved_config)
        resolved_temporary = resolved_path.with_suffix(".yaml.tmp")
        # Avoid importing OmegaConf at module import time to keep import latency small.
        from omegaconf import OmegaConf

        OmegaConf.save(OmegaConf.create(resolved_payload), resolved_temporary)
        os.replace(resolved_temporary, resolved_path)
    return output_path
