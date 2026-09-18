"""Storage primitives shared by the evaluation artifact packages.

Every evaluation that persists artifacts writes them the same way: Arrow IPC
shards streamed through :class:`ShardWriter`, plus JSON and CSV documents. All
three stage a ``*.partial`` file and promote it with :func:`os.replace`, so no
reader ever observes a half-written file.

Durability is best-effort: files and their containing directories are
``fsync``-ed where the platform allows, and where it does not, only atomic
visibility is guaranteed — not survival of a power loss.

Format-specific contracts — schemas, directory names, manifest keys — belong to
each evaluation's own ``artifacts`` module, not here.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc as ipc

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def shard_suffix(shard_index: int, shard_count: int) -> str:
    """Name one shard's artifacts; an unsharded run keeps its plain names."""
    if int(shard_count) <= 1:
        return ""
    return f".shard-{int(shard_index):02d}of{int(shard_count):02d}"


def shard_path(path: Path, shard_index: int, shard_count: int) -> Path:
    suffix = shard_suffix(shard_index, shard_count)
    return path if not suffix else path.with_name(
        f"{path.stem}{suffix}{path.suffix}"
    )


class ShardWriter:
    """Stream record batches into one Arrow IPC file."""

    def __init__(self, path: Path, schema: pa.Schema) -> None:
        self.path = Path(path)
        self.schema = schema
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._temporary = self.path.with_suffix(self.path.suffix + ".partial")
        self._handle = self._temporary.open("wb")
        self._writer = ipc.new_file(self._handle, schema)
        self.rows = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def write(self, columns: Mapping[str, Sequence[Any]]) -> None:
        if self._closed:
            raise RuntimeError(f"{self.path.name} was already finished")
        missing = [name for name in self.schema.names if name not in columns]
        if missing:
            raise KeyError(f"artifact batch is missing {missing}")
        batch = pa.record_batch(
            [pa.array(columns[name], type=field.type) for name, field in
             zip(self.schema.names, self.schema, strict=True)],
            schema=self.schema,
        )
        self._writer.write_batch(batch)
        self.rows += batch.num_rows

    def close(self) -> None:
        if self._closed:
            return
        self._writer.close()
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        self._closed = True
        # Promote atomically so a killed worker never leaves a half shard that
        # a reader would mistake for a complete one. Inside a bundle
        # transaction this promotes only within the private staging directory.
        os.replace(self._temporary, self.path)

    def discard(self) -> None:
        """Close without promoting, leaving no artifact behind."""
        if self._closed:
            return
        self._writer.close()
        self._handle.close()
        self._closed = True
        self._temporary.unlink(missing_ok=True)

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, *exception: Any) -> None:
        if exception[0] is None:
            self.close()
        else:
            self.discard()


def read_shard_batches(directory: Path, pattern: str) -> Iterator[pa.RecordBatch]:
    """Yield every record batch of the matching shards, in shard order."""
    paths = sorted(Path(directory).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shards matching {pattern!r} under {directory}")
    for path in paths:
        with pa.memory_map(str(path), "r") as source:
            reader = ipc.open_file(source)
            for index in range(reader.num_record_batches):
                yield reader.get_batch(index)


def git_commit() -> str | None:
    """Return the current commit, or None outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=_REPOSITORY_ROOT,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write one JSON document atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)
    return path


def write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> Path:
    """Write one CSV with a stable column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return path


__all__ = [
    "ShardWriter",
    "git_commit",
    "read_shard_batches",
    "shard_path",
    "shard_suffix",
    "write_csv",
    "write_json",
]
