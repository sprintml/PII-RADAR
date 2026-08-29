"""Stable entrypoint for Privasis profile-cache preprocessing."""

import hydra
from omegaconf import DictConfig

from .commands.precompute_privasis_profiles import _resolve_config, precompute

__all__ = ["main", "precompute"]


@hydra.main(
    version_base="1.3",
    config_path="../../../config/run",
    config_name="dataset/privasis_profiles/precompute",
)
def main(config: DictConfig) -> None:
    precompute(config)

if __name__ == "__main__":
    main()
