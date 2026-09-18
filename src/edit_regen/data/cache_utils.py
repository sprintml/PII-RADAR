"""Shared I/O, identity, and indexing primitives for versioned data caches."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.compute as pc


CACHE_MANIFEST_FILENAME = "manifest.json"


class ArrowRows:
    """Random-access Arrow IPC view backed by a memory-mapped file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._source = pa.memory_map(str(self.path), "r")
        self._table = pa.ipc.open_stream(self._source).read_all()
        self.column_names = self._table.column_names

    def __len__(self) -> int:
        return self._table.num_rows

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return {
            name: self._table[name][index].as_py() for name in self.column_names
        }

    def column_values(self, name: str, stop: int | None = None) -> list[Any]:
        column = self._table[name]
        if stop is not None:
            column = column.slice(0, int(stop))
        return column.to_pylist()

    def list_lengths(self, name: str, stop: int | None = None) -> list[int]:
        """Return each row's element count for a list column.

        Reads only the offsets, so a caller that needs how *many* elements a
        row has never materializes the elements themselves.
        """
        column = self._table[name]
        if stop is not None:
            column = column.slice(0, int(stop))
        return pc.list_value_length(column).to_pylist()


@dataclass(frozen=True)
class DatasetIndex:
    """Consistent bounded/duplicated indexing for cached datasets.

    ``num_samples`` takes the subset off the front of the cache. That is what a
    cache written as one homogeneous stream wants, and it is the default. A
    cache written in source order has no such prefix -- the multilingual
    templates are every OpenPII language and then all of Privasis-Zero, so
    their first 300k rows are one corpus in a handful of languages -- and
    ``even_stride`` asks instead for a subset spread evenly over the whole
    cache, which holds its mixture at whatever size was requested.
    """

    base_length: int
    duplicates: int
    # Cache rows the subset reaches across. Equal to `base_length` unless a
    # stride is in play, when it is the whole cache: a caller reads this many
    # rows of a column and hands them to `repeat`, which picks from them.
    span: int

    @classmethod
    def create(
        cls,
        available: int,
        *,
        num_samples: int | None,
        n_duplicates: int | None,
        even_stride: bool = False,
    ) -> "DatasetIndex":
        available = int(available)
        if available < 0:
            raise ValueError("available sample count must be non-negative")
        if num_samples is not None:
            if isinstance(num_samples, bool) or int(num_samples) < 0:
                raise ValueError("num_samples must be non-negative")
            base_length = min(int(num_samples), available)
        else:
            base_length = available
        duplicates = max(1, int(n_duplicates or 1))
        span = available if even_stride and base_length else base_length
        return cls(base_length=base_length, duplicates=duplicates, span=span)

    def _source(self, position: int) -> int:
        """The cache row one subset position reads.

        The identity without a stride. With one, positions are spread over the
        whole span rather than taken at a fixed step, so the tail of the cache
        is covered too -- the same even-stride cohort the evaluation code takes
        (`src.edit_regen.evaluation.profile_lm`).
        """
        if self.span == self.base_length:
            return position
        return min(position * self.span // self.base_length, self.span - 1)

    def __len__(self) -> int:
        return self.base_length * self.duplicates

    def resolve(self, index: int) -> int:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if self.base_length == 0:
            raise IndexError(index)
        return self._source(index % self.base_length)

    def repeat(self, values: list[Any] | tuple[Any, ...]) -> tuple[Any, ...]:
        # The uncapped case is every rank's startup over millions of rows, so it
        # slices rather than walking `_source` a row at a time.
        if self.span == self.base_length:
            base = tuple(values[: self.base_length])
        else:
            base = tuple(values[self._source(position)]
                         for position in range(self.base_length))
        return base * self.duplicates


def tokenizer_fingerprint(tokenizer) -> str:
    """Return a stable fingerprint of tokenization-affecting state."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        backend_state: Any = json.loads(backend.to_str())
        backend_state.pop("truncation", None)
        backend_state.pop("padding", None)
    else:
        get_vocab = getattr(tokenizer, "get_vocab", None)
        backend_state = sorted(get_vocab().items()) if callable(get_vocab) else None
    payload = {
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "backend": backend_state,
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "copy_token_id": getattr(tokenizer, "copy_token_id", None),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_identity(path: str | Path, include_hash: bool = False) -> dict[str, Any]:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    identity = {
        "path": str(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if include_hash:
        identity["sha256"] = sha256_file(resolved)
    return identity


def validate_source_identity(
    *,
    source_name: str,
    source_path: str | Path,
    stored: Mapping[str, Any],
    fail,
) -> None:
    """Validate a source file against a stored `source_identity(..., include_hash=True)` entry.

    Compares size (cheap) and sha256 (content) rather than mtime_ns, so caches
    built on one machine and copied (scp/rsync) to another remain valid even
    when timestamps aren't preserved.
    """
    try:
        size = Path(source_path).stat().st_size
    except OSError as error:
        fail(f"{source_name} cannot be read ({error})")
    if stored.get("size") != size:
        fail(f"{source_name} size changed")
    if stored.get("sha256") != sha256_file(source_path):
        fail(f"{source_name} content changed")


def read_json(path: str | Path, *, description: str = "JSON") -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read {description}: {error}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"Cannot read {description}: expected a JSON object")
    return payload


def write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def require_manifest_values(
    manifest: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    fail,
) -> None:
    for key, value in expected.items():
        if manifest.get(key) != value:
            fail(f"manifest {key}={manifest.get(key)!r}, expected {value!r}")


def read_cache_manifest(cache_path: str | Path, *, fail) -> dict[str, Any]:
    manifest_path = Path(cache_path) / CACHE_MANIFEST_FILENAME
    if not manifest_path.is_file():
        fail(f"{CACHE_MANIFEST_FILENAME} is missing")
    try:
        return read_json(manifest_path, description=str(manifest_path))
    except RuntimeError as error:
        fail(str(error))
    raise AssertionError("cache failure callback must raise")


def open_arrow_cache(
    path: str | Path,
    *,
    schema: pa.Schema,
    expected_rows: int,
    fail,
    rows_class=ArrowRows,
) -> ArrowRows:
    path = Path(path)
    if (
        isinstance(expected_rows, bool)
        or not isinstance(expected_rows, int)
        or expected_rows < 0
    ):
        fail("manifest record_count is invalid")
    if not path.is_file():
        fail(f"{path.name} is missing")
    try:
        rows = rows_class(path)
    except (OSError, pa.ArrowException) as error:
        fail(f"{path.name} cannot be read ({error})")
    if rows.column_names != schema.names:
        fail(
            f"{path.name} columns {rows.column_names!r} do not match "
            f"{schema.names!r}"
        )
    if len(rows) != expected_rows:
        fail(
            f"{path.name} has {len(rows)} rows, expected {expected_rows}"
        )
    return rows


def promote_cache_directory(
    temporary: Path,
    destination: Path,
    *,
    force: bool,
    exists_message: str | None = None,
) -> None:
    """Atomically publish a cache directory and restore the old cache on failure."""
    if destination.exists() and not force:
        raise FileExistsError(
            exists_message
            or f"Cache path already exists: {destination}. Pass --force to rebuild it."
        )
    backup = None
    if destination.exists():
        backup = destination.with_name(
            f".{destination.name}.backup-{uuid.uuid4().hex}"
        )
        os.replace(destination, backup)
    try:
        os.replace(temporary, destination)
    except BaseException:
        if backup is not None:
            os.replace(backup, destination)
        raise
    else:
        if backup is not None:
            shutil.rmtree(backup)


@contextmanager
def atomic_cache_directory(
    destination: str | Path,
    *,
    force: bool,
    exists_message: str | None = None,
) -> Iterator[Path]:
    """Yield a sibling build directory and publish it only after successful exit."""
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        raise FileExistsError(
            exists_message
            or f"Cache path already exists: {destination}. Pass --force to rebuild it."
        )
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.building-", dir=destination.parent
        )
    )
    try:
        yield temporary
        promote_cache_directory(
            temporary,
            destination,
            force=force,
            exists_message=exists_message,
        )
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


__all__ = [
    "CACHE_MANIFEST_FILENAME",
    "ArrowRows",
    "DatasetIndex",
    "atomic_cache_directory",
    "promote_cache_directory",
    "open_arrow_cache",
    "read_json",
    "read_cache_manifest",
    "require_manifest_values",
    "sha256_file",
    "source_identity",
    "tokenizer_fingerprint",
    "write_json",
]
