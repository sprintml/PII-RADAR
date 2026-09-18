"""Storage primitives shared by the evaluators.

The profile-LM evaluation streams its generations into Arrow IPC shards through
:class:`ShardWriter` and names per-shard outputs with :func:`shard_path`; the
format inventories are JSON documents written with :func:`write_json`. Every
writer stages a ``*.partial`` file and promotes it with :func:`os.replace`, so
no reader ever observes a half-written file.

Durability is best-effort: files are ``fsync``-ed where the platform allows,
and where it does not, only atomic visibility is guaranteed — not survival of a
power loss.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc as ipc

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
        # a reader would mistake for a complete one.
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


__all__ = ["ShardWriter", "shard_path", "shard_suffix", "write_json"]
