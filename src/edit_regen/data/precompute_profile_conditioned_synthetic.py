"""Compatibility entrypoint for profile-conditioned cache preprocessing."""

from .commands.precompute_profile_conditioned_synthetic import main, precompute

__all__ = ["main", "precompute"]

if __name__ == "__main__":
    main()
