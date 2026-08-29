"""Stable entrypoint for profile-conditioned cache preprocessing."""

import hydra
from omegaconf import DictConfig

from .commands.precompute_profile_conditioned_synthetic import precompute

__all__ = ["main", "precompute"]


@hydra.main(
    version_base="1.3",
    config_path="../../../config/run",
    config_name="dataset/privasis_profile_conditioned/precompute",
)
def main(config: DictConfig) -> None:
    precompute(config)

if __name__ == "__main__":
    main()
