"""Hydra composition helpers and resolved-dict conversion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from ._argument_constants import CONFIG_DIR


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
