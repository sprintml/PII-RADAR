"""The file layout of a profile root and the two shard formats.

Parquet (dictionary-encoded, zstd) is the training artifact; the gzipped JSONL mirror is what
`pii_quality.adapters.profiles.ProfileAdapter` reads, keeping the acceptance gate independent.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .constants import META_FIELDS, PII_FIELDS
from .render import VARIANT_FIELDS, canonical_field

PARQUET_DIR = "parquet"
JSONL_DIR = "jsonl"
PARQUET_COMPRESSION = "zstd"
MANIFEST_FILE = "manifest.json"


def shard_stem(shard_index: int, num_shards: int) -> str:
    """The file name, without suffix, both formats of one shard share."""
    return f"part-{shard_index:05d}-of-{num_shards:05d}"


def rows_table(rows: Sequence[dict[str, object]]) -> pa.Table:
    """Rows as bookkeeping, values, canonical twins of the variant fields, then provenance in each row's own order."""
    names = (*META_FIELDS, *PII_FIELDS, *(canonical_field(name) for name in VARIANT_FIELDS))
    provenance_type = pa.map_(pa.string(), pa.string())
    arrays = [pa.array([row.get(name) for row in rows], pa.string()) for name in names]
    arrays.append(pa.array([list(row.get("provenance", {}).items()) for row in rows], provenance_type))  # type: ignore
    schema = pa.schema([*(pa.field(name, pa.string()) for name in names), pa.field("provenance", provenance_type)])
    return pa.Table.from_arrays(arrays, schema=schema)


def write_parquet(table: pa.Table, path: Path) -> None:
    pq.write_table(table, path, compression=PARQUET_COMPRESSION, use_dictionary=True)


def write_jsonl(path: Path, rows: Iterable[dict[str, object]], *, sort_keys: bool = True) -> None:
    """One JSON object per line, gzipped, non-ASCII kept as is."""
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=sort_keys))
            handle.write("\n")


class ShardWriter:
    """Accumulates rows for one shard and writes both formats on close."""

    def __init__(self, out_dir: Path, shard_index: int, *, num_shards: int) -> None:
        self.out_dir = Path(out_dir)
        self.stem = shard_stem(shard_index, num_shards)
        self.rows: list[dict[str, object]] = []

    def add(self, row: dict[str, object]) -> None:
        self.rows.append(row)

    def close(self) -> None:
        (self.out_dir / PARQUET_DIR).mkdir(parents=True, exist_ok=True)
        (self.out_dir / JSONL_DIR).mkdir(parents=True, exist_ok=True)
        write_parquet(rows_table(self.rows), self.out_dir / PARQUET_DIR / f"{self.stem}.parquet")
        write_jsonl(self.out_dir / JSONL_DIR / f"{self.stem}.jsonl.gz", self.rows)
        self.rows.clear()


def write_manifest(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def read_manifest(root: Path) -> dict[str, object]:
    """A root's `manifest.json`, or an empty manifest when it has none."""
    path = Path(root) / MANIFEST_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def parquet_shards(root: Path) -> list[Path]:
    """A root's parquet shards in name order; a root without any is an error."""
    paths = sorted((Path(root) / PARQUET_DIR).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet shards under {Path(root) / PARQUET_DIR}")
    return paths
