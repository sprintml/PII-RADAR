"""Profile-reconstruction evaluation for the (V)AE presets.

The supported pipeline is two phases split at the GPU/CPU boundary:

``decode``
    Runs under Slurm on one GPU.  Composes the run's own Hydra preset, encodes
    and decodes a held-out cohort, and persists ``argmax`` token ids, per-profile
    cross-entropy, and raw posterior parameters as Arrow shards.

``metrics``
    Runs anywhere on CPU.  Reads those shards plus the manifest and writes the
    CSV tables, then installs ``REPORT_INSTRUCTIONS.md`` beside them.

``deterministic.evaluate_profile_reconstruction`` remains available as a
single-call, in-process evaluator for experiment scripts.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "ProfileReconstructionEvaluation": ".deterministic",
    "evaluate_profile_reconstruction": ".deterministic",
    "largest_equal_length_cohort": ".deterministic",
    "DecodeOptions": ".decode",
    "decode": ".decode",
    "shard_bounds": ".decode",
    "compute_metrics": ".metrics",
}

__all__ = [*_EXPORTS, "artifacts"]


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        if name == "artifacts":
            module = import_module(".artifacts", __name__)
            globals()[name] = module
            return module
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


# Aliases used by the package-level lazy export table, which needs names that
# do not collide across evaluation submodules.
def decode_profile_reconstruction(*args: Any, **kwargs: Any) -> Any:
    """Decode a held-out cohort; see :func:`.decode.decode`."""
    return import_module(".decode", __name__).decode(*args, **kwargs)


def compute_profile_reconstruction_metrics(*args: Any, **kwargs: Any) -> Any:
    """Write metric CSVs; see :func:`.metrics.compute_metrics`."""
    return import_module(".metrics", __name__).compute_metrics(*args, **kwargs)
