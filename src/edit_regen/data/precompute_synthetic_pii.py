"""Compatibility entrypoint for synthetic PII cache preprocessing."""

from .commands.precompute_synthetic_pii import main, precompute

__all__ = ["main", "precompute"]

if __name__ == "__main__":
    main()
