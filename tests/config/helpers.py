"""Shared builders for the config tests: the pinned preset, flattened configs and saved runs."""

from pathlib import Path

from omegaconf import OmegaConf

from src.edit_regen.config import RESOLVED_CONFIG_FILENAME, compose_config, config_to_dict
from tests.support.paths import CONFIG_DIR

# train.yaml has no default preset; tests of preset-independent behavior pin
# the ReGen recipe.
TEXT = "preset=regen_new_better"

PRESET_DIR = CONFIG_DIR / "pii-radar" / "preset"
PRESETS = sorted(
    str(path.relative_to(PRESET_DIR).with_suffix("")) for path in PRESET_DIR.rglob("*.yaml")
)

# The run name is the point of a preset of its own; everything it feeds
# (W&B run, output directory) follows it.
RENAMED = {"experiment_name", "trainer.run_name", "trainer.output_dir"}

# The data group a preset moves when it trains on other tasks.
DATA_GROUP = {"data.name", "data.tasks", "data.eval_tasks", "data.ip_eval_tasks"}


def leaf_values(payload, prefix=""):
    """Flatten a nested dict to {"dotted.path": leaf}."""
    leaves = {}
    for key, value in payload.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            leaves.update(leaf_values(value, f"{path}."))
        else:
            leaves[path] = value
    return leaves


def preset_leaves(preset):
    """The composed config of `preset` and its flattened leaves."""
    config = compose_config(overrides=[f"preset={preset}"])
    return config, leaf_values(config_to_dict(config))


def changes_from(base_preset, variant_preset):
    """The composed variant config and {path: variant value} of every leaf differing from the base.

    Paths in `RENAMED` are left out. A leaf the variant drops maps to None.
    """
    _, base = preset_leaves(base_preset)
    config, variant = preset_leaves(variant_preset)
    changed = {
        path: variant.get(path)
        for path in set(base) | set(variant)
        if path not in RENAMED and base.get(path) != variant.get(path)
    }
    return config, changed


def save_run(run_dir: Path, *, overrides):
    """Write a training run's resolved_config.yaml into `run_dir`, as save_args writes it."""
    run = compose_config(overrides=[*overrides, f"trainer.output_dir={run_dir}"])
    OmegaConf.save(OmegaConf.create(config_to_dict(run)), run_dir / RESOLVED_CONFIG_FILENAME)
    return run
