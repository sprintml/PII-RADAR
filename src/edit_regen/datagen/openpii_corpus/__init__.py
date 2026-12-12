"""Shared machinery for the persona <-> document corpora built on OpenPII templates.

The synth-swap API is exported lazily so importing the package never pulls in the profile store or `datasets`.
"""

from __future__ import annotations

SYNTH_SWAP_API = ("synth_swapped_dataset", "iter_synth_swapped", "iter_templates")


def __getattr__(name: str) -> object:
    if name in SYNTH_SWAP_API:
        from . import synth_swap

        return getattr(synth_swap, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
