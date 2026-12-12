"""The reference pickles of a run and the strategies they cover.

``prepare_reference_losses`` writes one pickle per model directory and dataset:
``<base-dir>/<method>/reference_pii_losses/<model>/<strategy>_{members,non_members}.pkl``,
a DataFrame with a row per ``(user_id, pii_type)`` the attack scored. A strategy is a
dataset-registry name with both a ``<strategy>_members`` and a
``<strategy>_non_members`` task. ``evaluate_mia`` and ``detection_rates`` read the
pickles through the helpers here.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ..data.registry import load_dataset_configs

# The Long Stories PII types, in the order every table lists them.
PII_TYPES = ["credit_card|number", "email", "name", "phone_number", "public_ipv4"]
PII_KEY_COLUMNS = ("user_id", "pii_type")
MEMBER_SUFFIX = "_members"
NON_MEMBER_SUFFIX = "_non_members"
REFERENCE_GROUP = "reference_pii_losses"
LEGACY_STRATEGY_PREFIX = "privasis_"
DEFAULT_BASELINE_STRATEGY = "long_stories_scenario0"


def load_configured_strategies(config_dir: Path) -> list[str]:
    """Strategies the registry declares as both ``<strategy>_members`` and ``<strategy>_non_members``."""
    if not any(config_dir.glob("*.yaml")):
        raise FileNotFoundError(f"No dataset configs in {config_dir}.")
    order: list[str] = []
    members: set[str] = set()
    non_members: set[str] = set()
    for name in load_dataset_configs(config_dir):
        if not isinstance(name, str):
            continue
        if name.endswith(NON_MEMBER_SUFFIX):
            base, side = name[: -len(NON_MEMBER_SUFFIX)], non_members
        elif name.endswith(MEMBER_SUFFIX):
            base, side = name[: -len(MEMBER_SUFFIX)], members
        else:
            continue
        side.add(base)
        if base not in order:
            order.append(base)
    paired = [strategy for strategy in order if strategy in members and strategy in non_members]
    if not paired:
        raise ValueError(f"No member/non-member strategy pairs in {config_dir}.")
    return paired


def pickle_paths(model_dir: Path, strategy: str) -> tuple[Path, Path]:
    return model_dir / f"{strategy}{MEMBER_SUFFIX}.pkl", model_dir / f"{strategy}{NON_MEMBER_SUFFIX}.pkl"


def load_frame(path: Path) -> pd.DataFrame:
    with path.open("rb") as handle:
        frame = pickle.load(handle)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame in {path}; got {type(frame)}.")
    return frame.reset_index()


def load_strategy_keys(members_path: Path, non_members_path: Path) -> frozenset[tuple[str, str]]:
    """The ``(user_id, pii_type)`` keys of a strategy's pickles: exactly the PII its scrubber missed."""
    keys: set[tuple[str, str]] = set()
    for path in (members_path, non_members_path):
        frame = load_frame(path)
        if missing := set(PII_KEY_COLUMNS).difference(frame.columns):
            raise ValueError(f"{path} lacks {sorted(missing)} to identify missed PII.")
        keys.update(zip(*(frame[column] for column in PII_KEY_COLUMNS)))
    return frozenset(keys)


def resolve_model_dirs(reference_root: Path, models: Sequence[str] | None) -> list[Path]:
    if models:
        model_dirs = [reference_root / model for model in models]
        if missing := [str(path) for path in model_dirs if not path.is_dir()]:
            raise FileNotFoundError(f"Missing model directories {missing}.")
        return model_dirs
    discovered = sorted(path for path in reference_root.iterdir() if path.is_dir())
    if not discovered:
        raise FileNotFoundError(f"No model directories found under {reference_root}.")
    return discovered


def discover_model_strategies(model_dir: Path, config_strategies: set[str]) -> list[str]:
    """Configured strategies with both pickles in ``model_dir``."""
    members = {path.stem.removesuffix(MEMBER_SUFFIX) for path in model_dir.glob(f"*{MEMBER_SUFFIX}.pkl")}
    non_members = {path.stem.removesuffix(NON_MEMBER_SUFFIX) for path in model_dir.glob(f"*{NON_MEMBER_SUFFIX}.pkl")}
    return sorted(members & non_members & config_strategies)


def strategy_stem(strategy: str) -> str:
    """A strategy without the source's ``privasis_`` prefix, as the transfer CSV's name spells its baseline."""
    return strategy.removeprefix(LEGACY_STRATEGY_PREFIX)


def index_strategy_dirs(model_dirs: Sequence[Path], config_strategies: set[str]) -> dict[str, Path]:
    """The model directory holding each strategy's pickles, preferring the one named after the strategy."""
    candidates: dict[str, list[Path]] = {}
    for model_dir in model_dirs:
        for strategy in discover_model_strategies(model_dir, config_strategies):
            candidates.setdefault(strategy, []).append(model_dir)
    resolved = {}
    for strategy, dirs in candidates.items():
        preferred = [d for d in dirs if d.name.endswith(strategy_stem(strategy))]
        resolved[strategy] = (preferred or sorted(dirs))[0]
    return resolved
