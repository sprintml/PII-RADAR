"""Random access to the 10.67M-profile pool, for the builds that pair its rows.

A pairing build (the template cache) materializes the pool's parquet into one
memory-mappable Arrow stream per subset (:func:`materialize_pool`) and draws
rows from it uniformly by split (:class:`ProfilePool`). If it is paired with a
tokenized pool cache (:mod:`.pool_cache`), the two must hold out the same
profiles (:func:`profile_cache_manifests`).
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ..cache_utils import (
    CACHE_MANIFEST_FILENAME,
    ArrowRows,
    read_json,
    source_identity,
)
from .address_parts import UnparseableAddress, parse_address
from .source import (
    IDENTITY_COLUMN,
    SPLITS,
    require_source_columns,
    subset_shards,
    validation_flags,
)
from .synthesis import render_row_normalizer


def materialize_pool(source_root: Path, subsets: Sequence[str], destination: Path,
                     keys: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Copy each subset's parquet into one memory-mappable Arrow stream.

    Random row access is what a pairing build needs and what parquet cannot
    give; an IPC file is shared read-only by every worker through the page
    cache.
    """
    columns = [IDENTITY_COLUMN, *keys]
    materialized = {}
    for subset in subsets:
        shards = subset_shards(source_root, subset)
        require_source_columns(shards, columns)
        table = pq.read_table([str(path) for path in shards], columns=columns)
        path = destination / f"{subset}.arrow"
        with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        materialized[subset] = {
            "path": path,
            "record_count": table.num_rows,
            "shards": [source_identity(shard, include_hash=True) for shard in shards],
        }
    return materialized


class ProfilePool:
    """Uniform draws from one split of the materialized pool.

    Every subset is split train/validation as the pool cache splits it
    (:func:`~.source.validation_flags`), so a document never renders from a
    profile the other split also renders from. A draw is uniform over every
    row of every subset, so a subset's size is its share of the pool.
    """

    def __init__(self, paths: Mapping[str, Path], *, validation_size: int, split_seed: int):
        self._rows: dict[str, ArrowRows] = {subset: ArrowRows(path)
                                            for subset, path in sorted(paths.items())}
        self._ordinals: dict[str, dict[str, Any]] = {split: {} for split in SPLITS}
        for subset, rows in self._rows.items():
            held_out = validation_flags(len(rows), validation_size, split_seed)
            self._ordinals["validation"][subset] = held_out.nonzero()[0]
            self._ordinals["train"][subset] = (~held_out).nonzero()[0]
        self._normalizers = {subset: render_row_normalizer(subset)[1] for subset in self._rows}
        # Address draws and the ones the parser could not cut, per subset. A
        # caller drains this into its own statistics, so a build can refuse a
        # source whose addresses stopped having the shape `split_address` reads
        # without walking the pool twice.
        self.counts: Counter = Counter()

    def row(self, subset: str, ordinal: int) -> tuple[str, dict[str, Any]]:
        row = self._rows[subset][int(ordinal)]
        normalize = self._normalizers[subset]
        if normalize is not None:
            row = normalize(row)
        return f"{subset}:{row[IDENTITY_COLUMN]}", row

    def sample(self, rng: random.Random, split: str, required: Sequence[str], *,
               exclude: str | Collection[str] | None = None,
               match: Callable[[Mapping[str, Any]], bool] | None = None,
               attempts: int = 1000) -> tuple[str, dict[str, Any]]:
        """Draw a profile stating every required field, distinct from ``exclude``.

        ``exclude`` is one identity or a collection of them. ``match`` is an
        extra condition on the row itself, which a caller needs when the
        condition is not "states this field".
        """
        excluded = frozenset(
            () if exclude is None else ((exclude,) if isinstance(exclude, str) else exclude)
        )
        subsets = list(self._ordinals[split])
        sizes = [len(self._ordinals[split][subset]) for subset in subsets]
        total = sum(sizes)
        for _ in range(attempts):
            draw = rng.randrange(total)
            for subset, size in zip(subsets, sizes, strict=True):
                if draw < size:
                    break
                draw -= size
            identity, row = self.row(subset, self._ordinals[split][subset][draw])
            if identity in excluded:
                continue
            if any(row.get(field) in (None, "") for field in required):
                continue
            # Every address part -- a bare street, a building number, and every
            # composed layout -- is cut out of `address`, so a row whose address
            # will not cut is not usable wherever one is required, and is
            # redrawn rather than rendered whole (`UnparseableAddress`).
            if "address" in required:
                self.counts[f"address_draws_{subset}"] += 1
                try:
                    parse_address(row)
                except UnparseableAddress:
                    self.counts[f"unparseable_address_{subset}"] += 1
                    continue
            if match is not None and not match(row):
                continue
            return identity, row
        constraint = (f" matching {getattr(match, 'description', 'the caller')}"
                      if match is not None else "")
        raise RuntimeError(
            f"No {split} profile with {sorted(required)}{constraint} in {attempts} draws"
        )


def require_profile_cache(profile_cache: Path | None, subsets: Sequence[str]) -> None:
    """Refuse a paired cache that is not on disk, before anything is read.

    :func:`profile_cache_manifests` cannot run until the pool has been
    materialized, because it compares record counts, and materializing is
    minutes of reading. This is the same existence check with nothing behind
    it, so a builder can make it as a precondition and fail in a second.
    """
    if profile_cache is None:
        return
    for subset in subsets:
        path = profile_cache / subset / CACHE_MANIFEST_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} does not exist, so this build cannot check that the "
                f"{subset} rows it draws are split the same way as {profile_cache}. "
                "Build that cache first, name another one, or pass an empty "
                "--profile-cache to state that this build is paired with none."
            )


def profile_cache_manifests(profile_cache: Path | None, subsets: Sequence[str], *,
                            validation_size: int, split_seed: int,
                            record_counts: Mapping[str, int]) -> dict[str, Any]:
    """Record, and check against, the paired cache the profiles are split like.

    The check is what keeps a document from being rendered with a profile the
    paired cache holds out, so a build either makes it or says it is not paired
    with a cache -- ``None``, which the CLIs spell ``--profile-cache ''``. A
    cache that was named and is not on disk raises. It used to be skipped, which
    left `profiles.cache_manifests` empty and said nothing, so a build that
    never ran the check was indistinguishable in its own manifest from one that
    passed it -- and a typo, or a default naming a cache that has not been
    rebuilt yet, silently disabled the guard.
    """
    recorded: dict[str, Any] = {}
    if profile_cache is None:
        return recorded
    require_profile_cache(profile_cache, subsets)
    for subset in subsets:
        path = profile_cache / subset / CACHE_MANIFEST_FILENAME
        manifest = read_json(path, description=str(path))
        expected = {"validation_size": validation_size, "split_seed": split_seed}
        actual = {key: manifest.get(key) for key in expected}
        if (actual != expected
                or manifest.get("source", {}).get("record_count") != record_counts[subset]):
            raise ValueError(
                f"{path} splits the pool with {actual} over "
                f"{manifest.get('source', {}).get('record_count')} rows; this build uses "
                f"{expected} over {record_counts[subset]}. The two would not share "
                "a validation split."
            )
        recorded[subset] = source_identity(path, include_hash=True)
    return recorded


__all__ = [
    "ProfilePool",
    "materialize_pool",
    "profile_cache_manifests",
    "require_profile_cache",
]
