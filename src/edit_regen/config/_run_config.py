"""Rebuild the model a checkpoint was trained as, from the config beside it.

Evaluation composes a preset to decide which datasets to score, and a preset
carries a *default* model topology. That default is only ever right by
coincidence: a run may have trained at a different ``upsample_factor``, LoRA
rank, or trainable set than the group its preset names, and the composed model
then either fails the checkpoint's identity check or, worse, restores into a
plausible-but-wrong topology. The run itself already recorded what it built --
``save_args`` writes ``resolved_config.yaml`` next to the checkpoint -- so the
model section is read back from there and the preset's model defaults are
discarded. Only ``model.*`` is restored: which benchmark to score, where to
write, and how to batch are properties of the evaluation, not of the run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

from ._argument_parsing import config_to_dict

# Written by `save_args` into every run's output directory.
RESOLVED_CONFIG_FILENAME = "resolved_config.yaml"
# The one data leaf a run's config decides for its evaluation.
MIXTURE_PATH = "data.mixture"

_UNSET = "<unset>"


def run_config_path(checkpoint_path: str | Path) -> Path | None:
    """Return the resolved config of the run a checkpoint belongs to.

    A run writes ``resolved_config.yaml`` beside its final ``model.pth`` and
    keeps its snapshots one directory below it (``best_validation/model.pth``),
    so the search is the checkpoint's own directory and its parent, and stops
    there: a config further up the tree belongs to a different run.
    """
    path = Path(checkpoint_path)
    directory = path.parent if path.suffix else path
    for candidate in (directory, directory.parent):
        resolved = candidate / RESOLVED_CONFIG_FILENAME
        if resolved.is_file():
            return resolved
    return None


def _task_overrides() -> tuple[str, ...]:
    """Return this process's Hydra command-line overrides, if it has any."""
    try:
        from hydra.core.hydra_config import HydraConfig

        if not HydraConfig.initialized():
            return ()
        return tuple(str(item) for item in HydraConfig.get().overrides.task)
    except Exception:
        # Composed programmatically (tests, `compose_config`): the caller passes
        # its own overrides, and having none is not an error.
        return ()


def _pinned_paths(overrides: Sequence[str]) -> list[str]:
    """Return the ``model.*`` paths a caller named explicitly.

    The run's config is authoritative for everything the caller did not name,
    but naming one is a deliberate act -- evaluating on a host without
    FlashAttention, or probing the checkpoint under a different topology -- so
    an explicit override survives the restore. A group selection
    (``model/lora=rank8``) pins its whole section; a leaf
    (``model.lora.rank=8``) pins only that leaf.
    """
    pinned = []
    for item in overrides:
        key = str(item).split("=", 1)[0].strip().lstrip("+~")
        if key.startswith("model.") or key == MIXTURE_PATH:
            pinned.append(key)
        elif key.startswith("model/"):
            pinned.append("model." + key.split("/")[1])
    return pinned


def _detached(value: Any) -> Any:
    """Return a plain copy, so a pin survives the section it was read from."""
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _leaves(payload: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    """Flatten a config section to dotted leaf paths, for a readable diff."""
    flattened: dict[str, Any] = {}
    for key, value in payload.items():
        path = f"{prefix}.{key}"
        if isinstance(value, Mapping):
            flattened.update(_leaves(value, path))
        else:
            flattened[path] = value
    return flattened


def _report(
    source: Path,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    pinned: Mapping[str, Any],
) -> None:
    """Print every model field the run's config changed, and every pin kept."""
    old = _leaves(before, "model")
    new = _leaves(after, "model")
    changes = [
        (path, old.get(path, _UNSET), new.get(path, _UNSET))
        for path in sorted(set(old) | set(new))
        if old.get(path, _UNSET) != new.get(path, _UNSET)
    ]
    if not changes:
        print(f"Model configuration matches {source}")
        return
    print(f"Model configuration restored from {source}:")
    for path, was, now in changes:
        print(f"  {path}: {was} -> {now}")
    for path, value in pinned.items():
        print(f"  {path}: {value} (kept, named on the command line)")


def with_run_model_config(
    config: Mapping[str, Any] | DictConfig,
    *,
    overrides: Sequence[str] | None = None,
) -> DictConfig:
    """Return ``config`` with its model section taken from the run's own config.

    ``evaluation.target_ckpt_path`` names the run; its ``resolved_config.yaml``
    then replaces every ``model.*`` section, except the paths ``overrides``
    names (defaulting to this process's Hydra command line). ``data.mixture``
    comes along: what the run was trained to rewrite is what its benchmarks
    score as edits, so a checkpoint is never scored under another mixture's
    taxonomy. A run that predates mixtures trained on v7's. A checkpoint with
    no resolved config next to it -- an exported or hand-copied one -- is left
    to the composed preset, with a warning, since there is nothing to read.
    """
    merged = OmegaConf.create(config_to_dict(config))
    target = OmegaConf.select(merged, "evaluation.target_ckpt_path")
    if target is None:
        return merged
    source = run_config_path(str(target))
    if source is None:
        print(
            f"! No {RESOLVED_CONFIG_FILENAME} beside {target}: the model is "
            "built from the composed preset, which must then match how the "
            "checkpoint was trained."
        )
        return merged
    saved = config_to_dict(OmegaConf.load(source))
    saved_model = saved.get("model")
    if not isinstance(saved_model, Mapping):
        raise ValueError(f"{source} records no model section")
    pinned = {
        path: _detached(OmegaConf.select(merged, path))
        for path in _pinned_paths(
            overrides if overrides is not None else _task_overrides()
        )
    }
    before = config_to_dict(merged).get("model", {})
    merged.model = OmegaConf.create(dict(saved_model))
    for path, value in pinned.items():
        OmegaConf.update(merged, path, value, force_add=True)
    _report(source, before, config_to_dict(merged).get("model", {}), pinned)
    if MIXTURE_PATH not in pinned:
        # Imported here: `data` imports this package at module scope.
        from src.edit_regen.data.contracts import DEFAULT_MIXTURE

        trained = (saved.get("data") or {}).get("mixture", DEFAULT_MIXTURE)
        if OmegaConf.select(merged, MIXTURE_PATH) != trained:
            print(f"  {MIXTURE_PATH}: {OmegaConf.select(merged, MIXTURE_PATH)} -> {trained}")
        OmegaConf.update(merged, MIXTURE_PATH, trained, force_add=True)
    return merged


__all__ = [
    "RESOLVED_CONFIG_FILENAME",
    "run_config_path",
    "with_run_model_config",
]
