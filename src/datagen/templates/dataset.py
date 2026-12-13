"""The on-disk layout every template dataset shares: one directory per source, parquet shards with gzipped JSONL
mirrors, per-shard stats files, the arrow schema of each template version, and the build's manifest files."""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from ..synth_profiles.writer import JSONL_DIR, PARQUET_COMPRESSION, PARQUET_DIR
from .types import TEMPLATE_VERSION, TEMPLATE_VERSION_V1, TEMPLATE_VERSION_V2, TEMPLATE_VERSION_V3
from .value_ids import VALUE_ID_FIELD

DATASET_NAME = "dataset_templates"
MANIFEST_NAME = "manifest.json"
BUILD_ARGS_NAME = "build_args.json"
# A v1 manifest predates the `template_version` key.
UNVERSIONED_MANIFEST_VERSION = TEMPLATE_VERSION_V1
STATS_SUFFIX = ".stats.json"
ROW_GROUP_SIZE = 2_000
READ_BATCH_ROWS = 2_000

Job = TypeVar("Job")
Result = TypeVar("Result")


def arrow_schema(version: int = TEMPLATE_VERSION) -> pa.Schema:
    """The schema of every shard of a template version; list columns are never null. v3 adds `value_id` as the last
    field of the span and kept structs; v1 and v2 share the older layout."""
    value_id = [(VALUE_ID_FIELD, pa.int16())] if version >= TEMPLATE_VERSION_V3 else []
    offsets = [("start", pa.int32()), ("end", pa.int32())]
    span = pa.struct([*offsets, ("type", pa.string()), ("source_label", pa.string()), ("value", pa.string()),
                      ("persona", pa.int16()), *value_id])
    kept = pa.struct([*offsets, ("label", pa.string()), ("value", pa.string()), ("persona", pa.int16()), *value_id])
    unlocated = pa.struct([("key", pa.string()), ("type", pa.string()), ("value", pa.string())])
    return pa.schema([
        ("source", pa.string()), ("source_id", pa.string()), ("row_idx", pa.int64()), ("language", pa.string()),
        ("script", pa.string()), ("template", pa.string()), ("spans", pa.list_(span)), ("kept_pii", pa.list_(kept)),
        ("unlocated", pa.list_(unlocated)), ("possible_leak", pa.bool_()), ("n_masked", pa.int32()),
    ])


def shard_stem(index: int, num_shards: int) -> str:
    return f"part-{index:05d}-of-{num_shards:05d}"


def source_dir(out_root: Path, source: str) -> Path:
    return Path(out_root) / source


def shard_paths(out_dir: Path, pattern: str = "*.parquet") -> list[Path]:
    """The parquet shards of one source directory, in name order."""
    return sorted((Path(out_dir) / PARQUET_DIR).glob(pattern))


def stats_paths(out_dir: Path) -> list[Path]:
    return shard_paths(out_dir, f"*{STATS_SUFFIX}")


def iter_rows(path: Path, columns: Sequence[str] | None = None) -> Iterator[dict[str, Any]]:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=READ_BATCH_ROWS, columns=columns):
        yield from batch.to_pylist()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def built_version(out_dir: Path) -> int | None:
    """The template version a source directory was built as: its manifest's, else its build arguments'; None when
    nothing was built there yet. A v1 manifest has no version key; build arguments without one predate v3."""
    if (manifest_path := Path(out_dir) / MANIFEST_NAME).exists():
        return int(read_json(manifest_path).get("template_version", UNVERSIONED_MANIFEST_VERSION))
    if (args_path := Path(out_dir) / BUILD_ARGS_NAME).exists():
        return int(read_json(args_path).get("template_version", TEMPLATE_VERSION_V2))
    return None


def fill_values(template: str, items: Sequence[Mapping[str, Any]], *,
                falsy_as_empty: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """The template with every item's `value` written over its offsets, and the items in text order at their new
    offsets. A null value fills as "None", or as "" with `falsy_as_empty` (the multi-person build's fill)."""
    pieces: list[str] = []
    placed: list[dict[str, Any]] = []
    cursor = length = 0
    for item in sorted(items, key=lambda item: int(item["start"])):
        value = str(item["value"] or "") if falsy_as_empty else str(item["value"])
        pieces.append(template[cursor:int(item["start"])])
        length += int(item["start"]) - cursor
        placed.append({**item, "start": length, "end": length + len(value)})
        pieces.append(value)
        length += len(value)
        cursor = int(item["end"])
    pieces.append(template[cursor:])
    return "".join(pieces), placed


def git_commit() -> str:
    """The commit the build runs from, for the manifest; '' outside a git checkout."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return ""


class ShardWriter:
    """`<out_dir>/parquet/<stem>.parquet` written in row groups of `ROW_GROUP_SIZE`, with its gzipped JSONL mirror
    `<out_dir>/jsonl/<stem>.jsonl.gz` when `jsonl`."""

    def __init__(self, out_dir: Path, stem: str, schema: pa.Schema, *, jsonl: bool) -> None:
        self._schema = schema
        self._buffer: list[Mapping[str, Any]] = []
        self._jsonl = None
        if jsonl:
            (Path(out_dir) / JSONL_DIR).mkdir(parents=True, exist_ok=True)
            self._jsonl = gzip.open(Path(out_dir) / JSONL_DIR / f"{stem}.jsonl.gz", "wt", encoding="utf-8",
                                    compresslevel=6)
        (Path(out_dir) / PARQUET_DIR).mkdir(parents=True, exist_ok=True)
        self._writer = pq.ParquetWriter(Path(out_dir) / PARQUET_DIR / f"{stem}.parquet", schema,
                                        compression=PARQUET_COMPRESSION, use_dictionary=True)

    def write(self, row: Mapping[str, Any]) -> None:
        self._buffer.append(row)
        if self._jsonl is not None:
            self._jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")
        if len(self._buffer) >= ROW_GROUP_SIZE:
            self._flush()

    def _flush(self) -> None:
        self._writer.write_table(pa.Table.from_pylist(self._buffer, schema=self._schema))
        self._buffer.clear()

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._buffer:
            self._flush()
        self._writer.close()
        if self._jsonl is not None:
            self._jsonl.close()


def run_shards(function: Callable[[Job], Result], jobs: Sequence[Job], *, workers: int,
               order: Callable[[Result], Any] | None = None,
               on_result: Callable[[Result], None] | None = None) -> list[Result]:
    """`function` over every job, in a forked pool unless one worker or one job; the pool's results sorted by
    `order` when given, else in completion order."""
    def collect(outputs: Iterator[Result]) -> list[Result]:
        results = []
        for result in outputs:
            results.append(result)
            if on_result is not None:
                on_result(result)
        return results

    if workers <= 1 or len(jobs) <= 1:
        return collect(map(function, jobs))
    with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        results = collect(pool.imap_unordered(function, jobs))
    return results if order is None else sorted(results, key=order)


@dataclass
class ShardTallies:
    """Per-shard statistics: `int` and `Counter` fields that add up across shards, except the shard's own `KEYS`.
    `OPTIONAL` counters may be missing from a stats file written before they existed."""

    KEYS: ClassVar[tuple[str, ...]] = ()
    OPTIONAL: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def counter_names(cls) -> tuple[str, ...]:
        return tuple(f.name for f in fields(cls) if f.default_factory is Counter)

    def merge(self, other: ShardTallies) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Counter):
                value.update(getattr(other, f.name))
            elif f.name not in self.KEYS:
                setattr(self, f.name, value + getattr(other, f.name))

    def counter_payload(self, name: str, counter: Counter[str]) -> dict[str, int]:
        return dict(sorted(counter.items()))

    def as_dict(self) -> dict[str, object]:
        # `dataclasses.asdict` rebuilds a Counter from (key, value) pairs and counts the pairs instead.
        return {f.name: self.counter_payload(f.name, value) if isinstance(value := getattr(self, f.name), Counter)
                else value for f in fields(self)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ShardTallies:
        stats = cls()
        for f in fields(cls):
            value = getattr(stats, f.name)
            if isinstance(value, Counter):
                raw = payload.get(f.name, {}) if f.name in cls.OPTIONAL else payload[f.name]
                value.update({str(k): int(v) for k, v in dict(raw).items()})
            else:
                setattr(stats, f.name, type(value)(payload[f.name]))
        return stats
