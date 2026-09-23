"""Repository paths and the small file helpers the paper visuals share."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


class DataError(ValueError):
    """An absent, ambiguous, changed, or incompatible evaluation artifact."""
