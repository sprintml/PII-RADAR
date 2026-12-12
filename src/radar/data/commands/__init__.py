"""Command-line entry points that build and check the data caches."""

from __future__ import annotations

import os


def default_workers(requested: int | None) -> int:
    """``--workers`` as given, else one per available CPU up to 32."""
    if requested is not None:
        return int(requested)
    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    return min(32, available)
