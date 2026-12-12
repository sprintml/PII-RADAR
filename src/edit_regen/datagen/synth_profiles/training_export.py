"""The training view of a profile root: one schema for both sets, rendered values only.

A full root carries, next to every rendered value, the `*_canonical` twin it was derived from, the
`provenance` map that names the authority behind each field and, for the Mockaroo export, the
`nulled_fields` / `gazetteer_misses` lists. A model that learns what a profile looks like should see
only the rendered fields, and the same fields whichever set a row came from, so the training root
keeps the intersection of the two schemas under the synthetic set's column names (Mockaroo's
`first_name`, `birthdate`, `postal_code`, `gender`, `job_title`, `company_name` are renamed), adds a
`source` column, and writes shard for shard in both formats. Mockaroo's `gender` values are lowercased
to match `sex`; every other value is copied as rendered. `mac_address` is held back from the view by
choice, though both sets state it; it stays available in the full root. v2 (2026-10-06) adds `url` and `iban`,
held back in v1, and the `generic_id` of the v2 full root, so a v1 full root no longer exports.
"""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import pyarrow as pa
import pyarrow.parquet as pq

from .writer import JSONL_DIR, PARQUET_COMPRESSION, PARQUET_DIR, write_manifest

MANIFEST_NAME = "manifest.json"

CANONICAL_SUFFIX = "_canonical"
# Bookkeeping about how a row was produced or cleaned; never a value a profile states.
AUDIT_COLUMNS = frozenset({"provenance", "nulled_fields", "gazetteer_misses"})

SOURCE_COLUMN = "source"
SOURCE_OURS = "ours"
SOURCE_MOCKAROO = "mockaroo"
# Mockaroo column -> the synthetic set's name for the same field.
MOCKAROO_RENAMES = MappingProxyType(
    {
        "first_name": "given_name",
        "birthdate": "date_of_birth",
        "postal_code": "postcode",
        "gender": "sex",
        "job_title": "occupation",
        "company_name": "employer",
    }
)
# Columns whose values are folded to lowercase so both sets share one vocabulary.
LOWERCASED_COLUMNS = frozenset({"sex"})
# The unified schema: the fields both sets state that the view keeps, in the synthetic set's order,
# then the source. Excluding a field here drops it from the view and lists it in the manifest.
TRAINING_FIELDS = (
    "profile_id",
    "region",
    "sex",
    "given_name",
    "last_name",
    "username",
    "email",
    "url",
    "employer",
    "occupation",
    "date_of_birth",
    "age",
    "city",
    "state",
    "postcode",
    "country",
    "address",
    "national_id",
    "tax_id",
    "passport",
    "driver_license",
    "generic_id",
    "credit_card_number",
    "card_expiry",
    "cvv",
    "iban",
    "phone_number",
    "ip_address",
    SOURCE_COLUMN,
)


def source_of(names: Sequence[str]) -> str:
    """Which set a shard belongs to, from its schema: only the Mockaroo export has `first_name`."""
    return SOURCE_MOCKAROO if "first_name" in names else SOURCE_OURS


def unified_table(table: pa.Table) -> pa.Table:
    """`table` renamed and reduced to `TRAINING_FIELDS`, with `source` appended."""
    import pyarrow.compute as pc

    source = source_of(table.column_names)
    renames = MOCKAROO_RENAMES if source == SOURCE_MOCKAROO else {}
    by_name = {renames.get(name, name): table[name] for name in table.column_names}
    missing = [name for name in TRAINING_FIELDS if name != SOURCE_COLUMN and name not in by_name]
    if missing:
        raise KeyError(f"shard lacks unified columns: {' '.join(missing)}")
    columns = []
    for name in TRAINING_FIELDS:
        if name == SOURCE_COLUMN:
            columns.append(pa.array([source] * table.num_rows, pa.string()))
            continue
        column = by_name[name]
        if name in LOWERCASED_COLUMNS:
            column = pc.utf8_lower(column)
        columns.append(column)
    return pa.table(columns, names=list(TRAINING_FIELDS))


def is_audit_column(name: str) -> bool:
    return name.endswith(CANONICAL_SUFFIX) or name in AUDIT_COLUMNS


def training_columns(names: Sequence[str]) -> tuple[str, ...]:
    """The columns of the full schema that the training view keeps, in their original order."""
    return tuple(name for name in names if not is_audit_column(name))


def _rows_as_json(table: pa.Table) -> list[str]:
    return [json.dumps(row, ensure_ascii=False, sort_keys=True) for row in table.to_pylist()]


def export_shard(args: tuple[str, str]) -> tuple[str, int]:
    """Rewrite one parquet shard (and its jsonl twin) without the audit columns; returns (stem, rows)."""
    source, out_root = args
    source_path = Path(source)
    kept = unified_table(pq.read_table(source_path))
    out = Path(out_root)
    pq.write_table(kept, out / PARQUET_DIR / source_path.name, compression=PARQUET_COMPRESSION, use_dictionary=True)
    stem = source_path.stem
    with gzip.open(out / JSONL_DIR / f"{stem}.jsonl.gz", "wt", encoding="utf-8") as handle:
        for line in _rows_as_json(kept):
            handle.write(line)
            handle.write("\n")
    return stem, kept.num_rows


def export_training_root(full_root: Path, out_root: Path, *, workers: int = 16) -> dict[str, object]:
    """Write the training view of `full_root` under `out_root` and return its manifest."""
    shards = sorted((full_root / PARQUET_DIR).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {full_root / PARQUET_DIR}")
    (out_root / PARQUET_DIR).mkdir(parents=True, exist_ok=True)
    (out_root / JSONL_DIR).mkdir(parents=True, exist_ok=True)
    schema_names = pq.read_schema(shards[0]).names
    source = source_of(schema_names)
    renames = MOCKAROO_RENAMES if source == SOURCE_MOCKAROO else {}
    dropped_columns = tuple(name for name in schema_names if renames.get(name, name) not in TRAINING_FIELDS)

    with mp.Pool(min(workers, len(shards))) as pool:
        results = pool.map(export_shard, [(str(path), str(out_root)) for path in shards])
    n_rows = sum(rows for _, rows in results)

    source_manifest_path = full_root / MANIFEST_NAME
    source_manifest = (
        json.loads(source_manifest_path.read_text(encoding="utf-8")) if source_manifest_path.exists() else {}
    )
    manifest: dict[str, object] = {
        "view": "training",
        "source": source,
        "source_root": str(full_root),
        "n_rows": n_rows,
        "num_shards": len(shards),
        "columns": list(TRAINING_FIELDS),
        "renamed_columns": dict(renames),
        "lowercased_columns": sorted(LOWERCASED_COLUMNS),
        "dropped_columns": list(dropped_columns),
        "source_manifest": {
            key: source_manifest.get(key)
            for key in ("dataset", "seed", "reference_date", "n_records", "n_kept", "count_by_region")
            if key in source_manifest
        },
    }
    write_manifest(out_root / MANIFEST_NAME, manifest)
    return manifest


def fill_report(root: Path) -> list[dict[str, object]]:
    """Per column of a root: how many rows carry a value and how many distinct values there are.

    Empty strings count as missing, like nulls; the distinct count is over the rendered values as
    written, so two spellings of one canonical value count twice.
    """
    import pyarrow.compute as pc

    shards = sorted((Path(root) / PARQUET_DIR).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {root / PARQUET_DIR}")
    names = [name for name in pq.read_schema(shards[0]).names if not is_audit_column(name)]
    n_rows = sum(pq.read_metadata(path).num_rows for path in shards)
    rows: list[dict[str, object]] = []
    for name in names:
        column = pa.concat_arrays(
            [pq.read_table(path, columns=[name])[name].combine_chunks() for path in shards]
        )
        if not pa.types.is_string(column.type) and not pa.types.is_large_string(column.type):
            continue
        present = column.filter(pc.and_(pc.is_valid(column), pc.not_equal(column, "")))
        n_present = len(present)
        n_distinct = len(pc.unique(present))
        rows.append(
            {
                "field": name,
                "n_rows": n_rows,
                "n_present": n_present,
                "present_share": n_present / max(n_rows, 1),
                "n_distinct": n_distinct,
                "distinct_share": n_distinct / max(n_present, 1),
            }
        )
    return rows


def format_fill_report(rows: Sequence[dict[str, object]]) -> str:
    """The report as a Markdown table."""
    lines = ["| field | present | present % | distinct | distinct % of present |", "|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['field']} | {row['n_present']:,} | {100 * float(row['present_share']):.2f} | "
            f"{row['n_distinct']:,} | {100 * float(row['distinct_share']):.2f} |"
        )
    return "\n".join(lines)
