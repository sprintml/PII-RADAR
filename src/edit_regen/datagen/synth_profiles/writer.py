"""Writing shards, in the two formats the two audiences need.

Parquet (dictionary-encoded, zstd) is the training artifact; the gzipped JSONL mirror is what
`pii_quality.adapters.profiles.ProfileAdapter` reads, keeping the acceptance gate independent.
Only the fields the renderer may re-spell carry a `_canonical` twin.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .constants import META_FIELDS, PII_FIELDS
from .render import VARIANT_FIELDS, canonical_field

PARQUET_DIR = "parquet"
JSONL_DIR = "jsonl"
PARQUET_COMPRESSION = "zstd"


def column_names() -> tuple[str, ...]:
    """Every column, in schema order: bookkeeping, values, canonical twins, provenance."""
    return (
        *META_FIELDS,
        *PII_FIELDS,
        *(canonical_field(name) for name in VARIANT_FIELDS),
        "provenance",
    )


def arrow_schema() -> pa.Schema:
    fields = [pa.field(name, pa.string()) for name in column_names() if name != "provenance"]
    fields.append(pa.field("provenance", pa.map_(pa.string(), pa.string())))
    return pa.schema(fields)


@dataclass
class ShardStats:
    """What one shard produced, merged into the build manifest."""

    shard_index: int
    n_records: int = 0
    n_by_region: dict[str, int] = field(default_factory=dict)
    n_nulled_fields: dict[str, int] = field(default_factory=dict)
    n_rebuilt: int = 0
    status_counts: dict[str, int] = field(default_factory=dict)

    def merge(self, other: "ShardStats") -> None:
        self.n_records += other.n_records
        for source, target in (
            (other.n_by_region, self.n_by_region),
            (other.n_nulled_fields, self.n_nulled_fields),
            (other.status_counts, self.status_counts),
        ):
            for key, value in source.items():
                target[key] = target.get(key, 0) + value
        self.n_rebuilt += other.n_rebuilt

    def as_dict(self) -> dict[str, object]:
        return {
            "shard_index": self.shard_index,
            "n_records": self.n_records,
            "n_rebuilt": self.n_rebuilt,
            "n_by_region": dict(sorted(self.n_by_region.items())),
            "n_nulled_fields": dict(sorted(self.n_nulled_fields.items())),
            "status_counts": dict(sorted(self.status_counts.items())),
        }


class ShardWriter:
    """Accumulates rows for one shard and writes both formats on close."""

    def __init__(self, out_dir: Path, shard_index: int, *, num_shards: int) -> None:
        self.out_dir = Path(out_dir)
        self.shard_index = shard_index
        self.num_shards = num_shards
        self.rows: list[dict[str, object]] = []

    @property
    def stem(self) -> str:
        return f"part-{self.shard_index:05d}-of-{self.num_shards:05d}"

    def add(self, row: dict[str, object]) -> None:
        self.rows.append(row)

    def _table(self) -> pa.Table:
        schema = arrow_schema()
        columns = {
            name: pa.array([row.get(name) for row in self.rows], pa.string())
            for name in column_names()
            if name != "provenance"
        }
        columns["provenance"] = pa.array(
            [list(row.get("provenance", {}).items()) for row in self.rows],
            pa.map_(pa.string(), pa.string()),
        )
        return pa.table({name: columns[name] for name in column_names()}, schema=schema)

    def close(self) -> None:
        (self.out_dir / PARQUET_DIR).mkdir(parents=True, exist_ok=True)
        (self.out_dir / JSONL_DIR).mkdir(parents=True, exist_ok=True)
        pq.write_table(
            self._table(),
            self.out_dir / PARQUET_DIR / f"{self.stem}.parquet",
            compression=PARQUET_COMPRESSION,
            use_dictionary=True,
        )
        with gzip.open(self.out_dir / JSONL_DIR / f"{self.stem}.jsonl.gz", "wt", encoding="utf-8") as handle:
            for row in self.rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
                handle.write("\n")
        self.rows.clear()


def write_manifest(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def jsonl_paths(out_dir: Path) -> Sequence[Path]:
    return sorted((Path(out_dir) / JSONL_DIR).glob("*.jsonl.gz"))
