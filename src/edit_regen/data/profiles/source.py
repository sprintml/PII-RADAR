"""The raw 10.67M pool as parquet: its subsets, shards, columns and split.

Both readers of the pool -- the tokenized cache (:mod:`.pool_cache`) and the
random-access draws of the pairing builds (:mod:`.pool`) -- find a subset's
shards, check that every serialized column is still exported, and hold out the
same rows (:func:`validation_flags`) from here.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


SPLITS = ("train", "validation")
# The pool's parquet export under the git-ignored data/datasets (a link to the shared copy).
DEFAULT_SOURCE_ROOT = str(Path(__file__).resolve().parents[4] / "data" / "datasets" / "dataset_training")
DEFAULT_SUBSETS = ("profiles", "mockaroo_profiles")
DEFAULT_VALIDATION_SIZE = 50_000
DEFAULT_SPLIT_SEED = 123

# The pool's profile_id column is the stable row identity; `source` is dropped
# from both the rendered text and the cache: it is constant within a subset and
# would hand the model its provenance for free.
IDENTITY_COLUMN = "profile_id"


def subset_shards(source_root: Path, subset: str) -> list[Path]:
    shards = sorted((source_root / subset / "parquet").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(
            f"No parquet shards under {source_root / subset / 'parquet'}"
        )
    return shards


def shard_row_counts(shards: Sequence[Path]) -> list[int]:
    """Read row counts from the parquet footers without touching the data."""
    return [pq.ParquetFile(path).metadata.num_rows for path in shards]


def shard_missing_columns(
    shards: Sequence[Path], columns: Sequence[str]
) -> dict[str, list[str]]:
    """Map each shard that lacks requested columns to the ones it is missing.

    Read from the parquet footers, so this costs one metadata read per shard.
    """
    missing: dict[str, list[str]] = {}
    for path in shards:
        available = set(pq.ParquetFile(path).schema_arrow.names)
        absent = [name for name in columns if name not in available]
        if absent:
            missing[str(path)] = absent
    return missing


def group_missing_columns(missing: Mapping[str, Sequence[str]]) -> dict[tuple[str, ...], list[str]]:
    """Shard file names by the set of columns they lack, in shard path order.

    A view that stopped exporting a column drops it from every shard, so a
    report names each set of absent columns once instead of once per shard.
    """
    grouped: dict[tuple[str, ...], list[str]] = {}
    for path, absent in sorted(missing.items()):
        grouped.setdefault(tuple(absent), []).append(Path(path).name)
    return grouped


def require_source_columns(shards: Sequence[Path], columns: Sequence[str]) -> None:
    """Refuse to build unless every shard carries every serialized column.

    ``ParquetFile.iter_batches(columns=...)`` drops names that the file does
    not have instead of raising, and :func:`render_profile` then skips the
    field as if it were null. Together they turn a column that disappeared
    upstream into a cache whose layout counts are silently zero for that field
    -- so check the footers before spending hours tokenizing.
    """
    missing = shard_missing_columns(shards, columns)
    if not missing:
        return
    detail = "; ".join(
        f"{', '.join(absent)} absent from {len(names)} of {len(shards)} shards "
        f"(e.g. {names[0]})"
        for absent, names in group_missing_columns(missing).items()
    )
    raise ValueError(
        f"Source parquet is missing serialized profile fields: {detail}. "
        "Check the source manifest's `dropped_columns` -- the pool view may "
        "have stopped exporting these fields. Restore them upstream, or drop "
        "them from the profile schema; building anyway would cache them as "
        "permanently empty."
    )


def iter_source_chunks(
    shards: Sequence[Path],
    columns: Sequence[str],
    *,
    chunk_size: int,
    limit: int | None,
) -> Iterator[tuple[int, list[dict[str, Any]]]]:
    """Yield ``(chunk_index, rows)`` in stable shard-then-row order.

    ``_source_index`` is the row's global ordinal across the subset's shards,
    which is what makes the split assignment reproducible.
    """
    chunk_index = 0
    source_index = 0
    pending: list[dict[str, Any]] = []
    for path in shards:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=chunk_size, columns=list(columns)
        ):
            for row in batch.to_pylist():
                if limit is not None and source_index >= limit:
                    break
                row["_source_index"] = source_index
                source_index += 1
                pending.append(row)
                if len(pending) >= chunk_size:
                    yield chunk_index, pending
                    chunk_index += 1
                    pending = []
            if limit is not None and source_index >= limit:
                break
        if limit is not None and source_index >= limit:
            break
    if pending:
        yield chunk_index, pending


def validation_flags(total: int, validation_size: int, split_seed: int) -> np.ndarray:
    """Return a boolean mask selecting the held-out rows.

    A seeded permutation over row ordinals keeps the split reproducible from the
    manifest alone, and independent of how the build was chunked or parallelized.
    """
    if validation_size >= total:
        raise ValueError(
            f"validation_size {validation_size} must be smaller than the subset's "
            f"{total} rows; lower --validation-size or raise --max-records-per-subset"
        )
    flags = np.zeros(total, dtype=bool)
    if validation_size > 0:
        held_out = np.random.default_rng(int(split_seed)).permutation(total)[
            :validation_size
        ]
        flags[held_out] = True
    return flags


__all__ = [
    "DEFAULT_SOURCE_ROOT",
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_SUBSETS",
    "DEFAULT_VALIDATION_SIZE",
    "IDENTITY_COLUMN",
    "SPLITS",
    "group_missing_columns",
    "iter_source_chunks",
    "require_source_columns",
    "shard_missing_columns",
    "shard_row_counts",
    "subset_shards",
    "validation_flags",
]
