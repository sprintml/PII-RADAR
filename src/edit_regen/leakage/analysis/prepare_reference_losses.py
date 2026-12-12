"""Stack every reference model's per-PII signal into one pickle per dataset.

Scans ``<base-dir>/<method>/<model>_ref_<i>/<dataset>.csv`` (the layout of
``src.edit_regen.leakage.attacks.informia``) and writes
``<output-root>/<method>/reference_pii_losses/<model>/<dataset>.pkl``. Each pickle
is a DataFrame indexed by ``(user_id, pii_type)`` with three object columns:

``conversation``
    The CSV's ``conversation`` value (None when the CSV has none).
``<target_column>``
    NumPy array of shape ``(num_refs, num_tokens)``: one row per reference model.
``in_out``
    NumPy ``int8`` array of shape ``(num_refs,)``: -1 where the reference model
    trained on the document, 1 where it did not.

Membership is the deterministic per-user split the reference models trained on:
the dataset's ``<stem>_ref`` config lists the member and non-member metadata, its
sorted user IDs are shuffled with ``RandomState(42 + ref_idx // 2)``, and even
references take the first half, odd ones the second.

    python -m src.edit_regen.leakage.analysis.prepare_reference_losses --methods long_stories_short --dry-run
    python -m src.edit_regen.leakage.analysis.prepare_reference_losses --methods long_stories_short --parallel 4 --force
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ..paths import CONFIG_ROOT, INFORMIA_ROOT, RESULTS_ROOT

# src/edit_regen/leakage/analysis/prepare_reference_losses.py -> repository root.
REPO_ROOT = Path(__file__).resolve().parents[4]

DATASET_CONFIG_DIR = CONFIG_ROOT / "datasets"
DEFAULT_PARALLEL = 4
DEFAULT_TARGET_COLUMN = "pii_losses"
CONVERSATION_COLUMN = "conversation"
USER_ID_COLUMN = "user_id"
PII_TYPE_COLUMN = "pii_type"
INDEX_COLUMNS = [USER_ID_COLUMN, PII_TYPE_COLUMN]
REFERENCE_SPLIT_SEED = 42

_REF_DIR_RE = re.compile(r"^(.+)_ref_?(\d+)$")
_SKIP_CSV_SUBSTRINGS = ("paired",)


@dataclass(frozen=True)
class ReferenceRun:
    method: str
    model: str
    dataset_stem: str
    csv_name: str
    ref_dirs: tuple[tuple[int, Path], ...]
    dataset_config_name: str
    target_column: str
    output_path: Path

    @property
    def ref_indices(self) -> tuple[int, ...]:
        return tuple(ref_idx for ref_idx, _ in self.ref_dirs)

    @property
    def label(self) -> str:
        return f"{self.method}/{self.model}/{self.dataset_stem}"


@dataclass(frozen=True)
class RunResult:
    run: ReferenceRun
    rows: int | None
    skipped: bool = False


def load_dataset_configs(config_dir: Path = DATASET_CONFIG_DIR) -> dict[str, dict[str, Any]]:
    """Every dataset entry of the YAML registry, without constructing a dataset."""
    configs: dict[str, dict[str, Any]] = {}
    for yaml_file in sorted(config_dir.glob("*.yaml")):
        with yaml_file.open("r") as handle:
            data = yaml.safe_load(handle)
        if isinstance(data, dict):
            configs.update(data)
    return configs


def output_group_name(target_column: str) -> str:
    """``reference_pii_losses`` for the default column, ``reference_<column>`` otherwise."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", target_column).strip("_") or "signal"
    return f"reference_{slug}"


def candidate_reference_config_names(dataset_stem: str) -> list[str]:
    """Config names that may hold the reference split of an inference CSV stem, most specific first."""
    candidates: list[str] = []
    for role in ("non_members", "members"):
        if dataset_stem.endswith(f"_{role}"):
            candidates.append(f"{dataset_stem[: -len(role) - 1]}_ref")
            break
    for candidate in (dataset_stem, f"{dataset_stem}_ref"):
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def resolve_reference_config_name(dataset_stem: str, dataset_configs: dict[str, dict[str, Any]]) -> str | None:
    for candidate in candidate_reference_config_names(dataset_stem):
        if "metadata_paths" in dataset_configs.get(candidate, {}):
            return candidate
    return None


def discover_reference_models(method_dir: Path) -> dict[str, tuple[tuple[int, Path], ...]]:
    """``model -> ((ref_idx, ref_dir), ...)`` for every ``<model>_ref_<i>`` directory of a method."""
    models: dict[str, list[tuple[int, Path]]] = {}
    if not method_dir.is_dir():
        return {}
    for child in sorted(method_dir.iterdir()):
        match = _REF_DIR_RE.match(child.name) if child.is_dir() else None
        if match is not None:
            models.setdefault(match.group(1), []).append((int(match.group(2)), child))
    return {model: tuple(sorted(refs)) for model, refs in sorted(models.items())}


def _shared_csv_names(ref_dirs: tuple[tuple[int, Path], ...]) -> list[str]:
    shared: set[str] | None = None
    for _, ref_dir in ref_dirs:
        names = {
            path.name
            for path in ref_dir.glob("*.csv")
            if not any(skip in path.stem for skip in _SKIP_CSV_SUBSTRINGS)
        }
        shared = names if shared is None else shared & names
    return sorted(shared or [])


def _has_required_columns(csv_path: Path, target_column: str) -> bool:
    try:
        columns = set(pd.read_csv(csv_path, nrows=0).columns)
    except Exception as exc:
        print(f"  [SKIP] Could not read {csv_path}: {exc}", file=sys.stderr)
        return False
    return {USER_ID_COLUMN, PII_TYPE_COLUMN, target_column} <= columns


def discover_runs(
    base_dir: Path,
    output_root: Path,
    dataset_configs: dict[str, dict[str, Any]],
    *,
    methods: list[str] | None = None,
    models: list[str] | None = None,
    target_column: str = DEFAULT_TARGET_COLUMN,
) -> list[ReferenceRun]:
    """Every (method, model, dataset) whose CSV every reference directory holds."""
    if not base_dir.is_dir():
        print(f"Base directory {base_dir} does not exist.", file=sys.stderr)
        return []
    if methods is None:
        methods = sorted(path.name for path in base_dir.iterdir() if path.is_dir())

    runs: list[ReferenceRun] = []
    for method in methods:
        method_dir = base_dir / method
        if not method_dir.is_dir():
            print(f"  [SKIP] Method dir {method_dir} not found.", file=sys.stderr)
            continue
        for model, ref_dirs in discover_reference_models(method_dir).items():
            if models is not None and model not in models:
                continue
            for csv_name in _shared_csv_names(ref_dirs):
                stem = Path(csv_name).stem
                config_name = resolve_reference_config_name(stem, dataset_configs)
                if config_name is None:
                    print(f"  [SKIP] No reference config for {method}/{model}/{csv_name}.", file=sys.stderr)
                    continue
                first_csv = ref_dirs[0][1] / csv_name
                if not _has_required_columns(first_csv, target_column):
                    print(f"  [SKIP] Missing required columns in {first_csv}.", file=sys.stderr)
                    continue
                runs.append(
                    ReferenceRun(
                        method=method,
                        model=model,
                        dataset_stem=stem,
                        csv_name=csv_name,
                        ref_dirs=ref_dirs,
                        dataset_config_name=config_name,
                        target_column=target_column,
                        output_path=output_root / method / output_group_name(target_column) / model / f"{stem}.pkl",
                    )
                )
    return runs


def parse_array_value(value: Any, target_column: str) -> np.ndarray:
    """One CSV cell (a list literal) as a 1D float array."""
    if isinstance(value, np.ndarray):
        array = value
    elif isinstance(value, list):
        array = np.asarray(value)
    elif isinstance(value, str):
        array = np.asarray(ast.literal_eval(value))
    else:
        raise TypeError(f"Unsupported {target_column} value: {type(value)!r}")
    array = array.astype(float, copy=False)
    if array.ndim != 1:
        raise ValueError(f"Expected 1D {target_column}, got shape {array.shape}")
    return array


def read_ref_data(csv_path: Path, target_column: str) -> pd.DataFrame:
    """One reference model's CSV indexed by ``(user_id, pii_type)``."""
    columns = set(pd.read_csv(csv_path, nrows=0).columns)
    selected = [USER_ID_COLUMN, target_column, PII_TYPE_COLUMN]
    if CONVERSATION_COLUMN in columns:
        selected.append(CONVERSATION_COLUMN)
    frame = pd.read_csv(csv_path, usecols=selected, dtype={USER_ID_COLUMN: str})
    if frame[USER_ID_COLUMN].isna().any():
        raise ValueError(f"{csv_path} has missing {USER_ID_COLUMN} values")
    if CONVERSATION_COLUMN not in frame:
        frame[CONVERSATION_COLUMN] = None
    duplicated = frame[INDEX_COLUMNS].duplicated(keep=False)
    if duplicated.any():
        user, pii_type = frame.loc[duplicated, INDEX_COLUMNS].iloc[0]
        raise ValueError(f"{csv_path} has duplicate {USER_ID_COLUMN},{PII_TYPE_COLUMN} {user},{pii_type}")
    frame[USER_ID_COLUMN] = frame[USER_ID_COLUMN].astype(str)
    frame[target_column] = frame[target_column].map(lambda value: parse_array_value(value, target_column))
    return frame.set_index(INDEX_COLUMNS).sort_index()


def _resolve_metadata_path(metadata_path: str | Path) -> Path:
    """A registry path as written (absolute or relative to the CWD), else under the repository root."""
    path = Path(metadata_path)
    if path.is_absolute() or path.exists():
        return path
    return REPO_ROOT / path


def reference_user_ids(dataset_config: dict[str, Any], ref_indices: tuple[int, ...]) -> dict[int, set[str]]:
    """The users every reference model trained on: half of the config's sorted users, per its pair's shuffle."""
    users: set[str] = set()
    for metadata_path in dataset_config["metadata_paths"]:
        resolved = _resolve_metadata_path(metadata_path)
        with resolved.open("r") as handle:
            metadata = json.load(handle)
        if not isinstance(metadata, list):
            raise ValueError(f"Expected a metadata list in {resolved}")
        users.update(str(item.get(USER_ID_COLUMN, "unknown")) for item in metadata)

    unique_users = sorted(users)
    num_users = len(unique_users)
    if num_users == 0 or num_users % 2:
        raise ValueError(f"Reference splits need a nonzero, even number of users; got {num_users}.")

    shuffled_by_pair: dict[int, list[str]] = {}
    selected: dict[int, set[str]] = {}
    for ref_idx in ref_indices:
        pair_idx = ref_idx // 2
        if pair_idx not in shuffled_by_pair:
            order = np.arange(num_users)
            np.random.RandomState(REFERENCE_SPLIT_SEED + pair_idx).shuffle(order)
            shuffled_by_pair[pair_idx] = [unique_users[i] for i in order]
        shuffled = shuffled_by_pair[pair_idx]
        half = num_users // 2
        selected[ref_idx] = set(shuffled[:half] if ref_idx % 2 == 0 else shuffled[half:])
    return selected


def build_in_out_mask(user_id: str, ref_indices: tuple[int, ...], members: dict[int, set[str]]) -> np.ndarray:
    """-1 for every reference that trained on the user's document, 1 otherwise."""
    return np.asarray([-(int(user_id in members[ref_idx]) * 2 - 1) for ref_idx in ref_indices], dtype=np.int8)


def assemble_reference_losses(run: ReferenceRun, dataset_configs: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """The pickle of one run: every reference's signal aligned on the rows all of them scored."""
    ref_indices = run.ref_indices
    members = reference_user_ids(dataset_configs[run.dataset_config_name], ref_indices)
    data_by_ref = {ref_idx: read_ref_data(ref_dir / run.csv_name, run.target_column) for ref_idx, ref_dir in run.ref_dirs}
    aligned = pd.concat(
        {ref_idx: data_by_ref[ref_idx][run.target_column] for ref_idx in ref_indices}, axis=1, join="inner"
    ).sort_index()
    if aligned.empty:
        raise ValueError(f"No shared {INDEX_COLUMNS} rows for {run.label}")
    conversations = data_by_ref[ref_indices[0]][CONVERSATION_COLUMN].reindex(aligned.index)

    stacked: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for key, row in aligned.iterrows():
        arrays = [row[ref_idx] for ref_idx in ref_indices]
        if len({len(array) for array in arrays}) != 1:
            detail = ", ".join(f"ref_{i}={len(a)}" for i, a in zip(ref_indices, arrays, strict=True))
            raise ValueError(f"Mismatched {run.target_column} lengths for {key}: {detail}")
        stacked.append(np.stack(arrays, axis=0))
        masks.append(build_in_out_mask(key[0], ref_indices, members))

    return pd.DataFrame(
        {CONVERSATION_COLUMN: conversations.tolist(), run.target_column: stacked, "in_out": masks},
        index=aligned.index,
    )


def _run_to_pickle(run: ReferenceRun, dataset_configs: dict[str, dict[str, Any]], *, force: bool) -> RunResult:
    if run.output_path.exists() and not force:
        return RunResult(run=run, rows=None, skipped=True)
    frame = assemble_reference_losses(run, dataset_configs)
    run.output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(run.output_path)
    return RunResult(run=run, rows=len(frame))


def run_all(
    runs: list[ReferenceRun], dataset_configs: dict[str, dict[str, Any]], *, force: bool, parallel: int
) -> tuple[int, list[tuple[ReferenceRun, str]]]:
    """Build every run, in worker processes when ``parallel > 1``; the count written and the failures."""
    written, failed = 0, []
    workers = max(1, min(parallel, len(runs)))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_run_to_pickle, run, dataset_configs, force=force): run for run in runs}
        for i, future in enumerate(as_completed(futures), 1):
            run = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                failed.append((run, str(exc)))
                print(f"[FAIL {i}/{len(runs)}] {run.label}: {exc}", file=sys.stderr)
                continue
            if result.skipped:
                print(f"[SKIP {i}/{len(runs)}] {run.output_path} exists (use --force to overwrite)")
                continue
            written += 1
            print(f"[DONE {i}/{len(runs)}] {run.label} rows={result.rows} saved={run.output_path}")
    return written, failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", type=Path, default=INFORMIA_ROOT)
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--config-dir", type=Path, default=DATASET_CONFIG_DIR)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--target-column", default=DEFAULT_TARGET_COLUMN, help="CSV column to stack across references.")
    parser.add_argument("--parallel", type=int, default=min(DEFAULT_PARALLEL, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_configs = load_dataset_configs(args.config_dir)
    runs = discover_runs(
        args.base_dir,
        args.output_root,
        dataset_configs,
        methods=args.methods,
        models=args.models,
        target_column=args.target_column,
    )
    if not runs:
        print("No valid reference-loss runs found.", file=sys.stderr)
        return
    print(f"Discovered {len(runs)} run(s).")
    if args.dry_run:
        for run in runs:
            print(f"[DRY] {run.label} refs={list(run.ref_indices)} config={run.dataset_config_name} -> {run.output_path}")
        return
    written, failed = run_all(runs, dataset_configs, force=args.force, parallel=args.parallel)
    print(f"Done. Wrote {written} pickle(s); {len(failed)} run(s) failed.")
    if failed:
        print("\nFailed runs:", file=sys.stderr)
        for run, error in failed:
            print(f"  {run.label}: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
