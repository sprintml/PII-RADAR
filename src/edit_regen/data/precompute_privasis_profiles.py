"""Compatibility entrypoint for Privasis profile-cache preprocessing."""

from .commands.precompute_privasis_profiles import main, precompute

__all__ = ["main", "precompute"]

if __name__ == "__main__":
    main()
