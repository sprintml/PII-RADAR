"""One generic identifier per profile, and the v2 full root that carries it.

A profile states a single `generic_id` (user decision, 2026-10-06): one value stands in for every record number a
document cites -- case, customer, employee, patient, policy, licence -- so its shape names none of them (random letter
codes, never `EMP` or `MRN`). The shapes copy the identifiers the benchmarks annotate (`CUS284193`, `EMP-04821`,
`CS-2024-11587`, `4923815760`, `A7892534`, `083-2765198450`). Each profile draws from a stream seeded by its
`profile_id`, so a rebuild is byte-identical; a value whose letters and digits are already taken, in either set, is
redrawn from the profile's next stream.

The v2 full root is the v1 root plus that column (after `driver_license`) and its provenance entry; every other
column is copied unchanged, and v1 is never written to.
"""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import random
import string
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..common.hashing import derive_seed
from .training_export import MANIFEST_NAME, SOURCE_OURS, source_of
from .writer import JSONL_DIR, PARQUET_COMPRESSION, PARQUET_DIR, write_manifest

GENERIC_ID_FIELD = "generic_id"
GENERIC_ID_VERSION = 1
GENERIC_ID_PROVENANCE = f"synthetic:generic_id_v{GENERIC_ID_VERSION}"
SEED_NAMESPACE = "generic_id"
# The column the new one is written after; both sets state it.
ANCHOR_FIELD = "driver_license"
PROVENANCE_FIELD = "provenance"
PROFILE_ID_FIELD = "profile_id"
# Streams a profile may try before the value space is called full; a handful of redraws is all 10.7M profiles need.
MAX_ATTEMPTS = 64
LETTERS = string.ascii_uppercase
YEARS = tuple(range(2015, 2027))
# Rows turned into Python objects at a time while writing the JSONL mirror; a whole shard at once costs gigabytes.
JSONL_BATCH_ROWS = 20_000
# Small files beside the shards that describe the set, copied as they are.
SIDECAR_FILES = ("pii_sources.json",)


def _letters(rng: random.Random, count: int) -> str:
    return "".join(rng.choice(LETTERS) for _ in range(count))


def _digits(rng: random.Random, count: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(count))


def _letters_digits(rng: random.Random) -> str:
    return f"{_letters(rng, 3)}{_digits(rng, 6)}"


def _prefix_number(rng: random.Random) -> str:
    return f"{_letters(rng, rng.choice((2, 3)))}-{_digits(rng, rng.choice((5, 6)))}"


def _prefix_year_number(rng: random.Random) -> str:
    return f"{_letters(rng, 2)}-{rng.choice(YEARS)}-{_digits(rng, 5)}"


def _all_digits(rng: random.Random) -> str:
    return _digits(rng, 10)


def _letter_digits(rng: random.Random) -> str:
    return f"{rng.choice(LETTERS)}{_digits(rng, 7)}"


def _digit_groups(rng: random.Random) -> str:
    return f"{_digits(rng, 3)}-{_digits(rng, 7)}"


# Drawn uniformly; the comment is the benchmark spelling each shape copies.
SHAPES: tuple[tuple[str, Callable[[random.Random], str]], ...] = (
    ("letters_digits", _letters_digits),  # CUS284193
    ("prefix_number", _prefix_number),  # EMP-04821
    ("prefix_year_number", _prefix_year_number),  # CS-2024-11587
    ("digits", _all_digits),  # 4923815760
    ("letter_digits", _letter_digits),  # A7892534
    ("digit_groups", _digit_groups),  # 083-2765198
)


def canonical_generic_id(value: str) -> str:
    """The letters and digits of an identifier, upper-cased: `ab-123` and `AB123` are one value."""
    return "".join(char for char in value if char.isalnum()).upper()


def generic_id(profile_id: str, attempt: int = 0) -> str:
    """The identifier `profile_id` draws on its `attempt`-th stream; attempt 0 is its first choice."""
    rng = random.Random(derive_seed(SEED_NAMESPACE, GENERIC_ID_VERSION, profile_id, attempt))
    _, render = SHAPES[rng.randrange(len(SHAPES))]
    return render(rng)


def assign_generic_ids(profile_ids: Iterable[str], taken: set[str]) -> list[str]:
    """One identifier per profile, unique against `taken` and each other by canonical form.

    `taken` holds canonical forms and grows by every value issued, so one set threaded through several calls keeps
    the identifiers unique across all of them. Raises RuntimeError when a profile exhausts `MAX_ATTEMPTS` streams.
    """
    issued: list[str] = []
    for profile_id in profile_ids:
        for attempt in range(MAX_ATTEMPTS):
            value = generic_id(profile_id, attempt)
            canonical = canonical_generic_id(value)
            if canonical not in taken:
                break
        else:
            raise RuntimeError(f"no free generic_id for {profile_id!r} after {MAX_ATTEMPTS} attempts")
        taken.add(canonical)
        issued.append(value)
    return issued


def with_generic_ids(table: pa.Table, values: Sequence[str]) -> pa.Table:
    """`table` with the identifier column after `ANCHOR_FIELD` and its provenance entry added to every row."""
    if len(values) != table.num_rows:
        raise ValueError(f"{len(values)} identifiers for {table.num_rows} rows")
    names = table.column_names
    index = names.index(ANCHOR_FIELD) + 1 if ANCHOR_FIELD in names else len(names)
    table = table.add_column(index, pa.field(GENERIC_ID_FIELD, pa.string()), pa.array(list(values), pa.string()))
    if PROVENANCE_FIELD not in names:
        return table
    position = table.column_names.index(PROVENANCE_FIELD)
    provenance_type = table.schema.field(PROVENANCE_FIELD).type
    provenance = pa.array(
        [[*(pairs or []), (GENERIC_ID_FIELD, GENERIC_ID_PROVENANCE)] for pairs in table[PROVENANCE_FIELD].to_pylist()],
        provenance_type,
    )
    return table.set_column(position, table.schema.field(PROVENANCE_FIELD), provenance)


def _json_row(row: dict[str, object], map_columns: Sequence[str], *, sort_keys: bool) -> str:
    for name in map_columns:
        if row.get(name) is not None:
            row[name] = dict(row[name])
    return json.dumps(row, ensure_ascii=False, sort_keys=sort_keys)


@dataclass(frozen=True)
class ShardTask:
    """One shard to rewrite: where it is read from, where it goes, and the identifiers of its rows in order."""

    source_path: str
    out_dir: str
    values: tuple[str, ...]


def write_shard(task: ShardTask) -> tuple[str, int]:
    """Write one v2 shard in both formats; the JSONL mirror keeps its set's key order (sorted for ours)."""
    source_path = Path(task.source_path)
    table = with_generic_ids(pq.read_table(source_path), task.values)
    out_dir = Path(task.out_dir)
    pq.write_table(table, out_dir / PARQUET_DIR / source_path.name, compression=PARQUET_COMPRESSION,
                   use_dictionary=True)
    map_columns = [field.name for field in table.schema if pa.types.is_map(field.type)]
    sort_keys = source_of(table.column_names) == SOURCE_OURS
    with gzip.open(out_dir / JSONL_DIR / f"{source_path.stem}.jsonl.gz", "wt", encoding="utf-8") as handle:
        for batch in table.to_batches(max_chunksize=JSONL_BATCH_ROWS):
            for row in batch.to_pylist():
                handle.write(_json_row(row, map_columns, sort_keys=sort_keys))
                handle.write("\n")
    return source_path.stem, table.num_rows


def shard_paths(set_root: Path) -> list[Path]:
    paths = sorted((Path(set_root) / PARQUET_DIR).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet shards under {Path(set_root) / PARQUET_DIR}")
    return paths


def write_set(set_root: Path, out_root: Path, taken: set[str], *, workers: int = 16) -> dict[str, object]:
    """Write the v2 copy of one profile set and return its manifest; `taken` carries uniqueness across sets."""
    set_root, out_root = Path(set_root), Path(out_root)
    if set_root.resolve() == out_root.resolve():
        raise ValueError(f"refusing to write {set_root} in place: v2 goes to its own root")
    paths = shard_paths(set_root)
    tasks = []
    for path in paths:
        profile_ids = pq.read_table(path, columns=[PROFILE_ID_FIELD])[PROFILE_ID_FIELD].to_pylist()
        tasks.append(ShardTask(str(path), str(out_root), tuple(assign_generic_ids(profile_ids, taken))))
    (out_root / PARQUET_DIR).mkdir(parents=True, exist_ok=True)
    (out_root / JSONL_DIR).mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(min(workers, len(tasks))) as pool:
        results = pool.map(write_shard, tasks)
    for name in SIDECAR_FILES:
        if (set_root / name).exists():
            (out_root / name).write_bytes((set_root / name).read_bytes())
    source_manifest_path = set_root / MANIFEST_NAME
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8")) if source_manifest_path.exists() else {}
    manifest["v2"] = {
        "derived_from": str(set_root),
        "added_fields": {GENERIC_ID_FIELD: {"after": ANCHOR_FIELD, "provenance": GENERIC_ID_PROVENANCE,
                                             "shapes": [name for name, _ in SHAPES], "version": GENERIC_ID_VERSION}},
        "n_rows": sum(rows for _, rows in results),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_manifest(out_root / MANIFEST_NAME, manifest)
    return manifest


def check_set(v1_root: Path, v2_root: Path) -> list[str]:
    """Problems found comparing a v2 set with its v1 source: anything but the added column and entry differing."""
    problems: list[str] = []
    v1_paths = shard_paths(v1_root)
    v2_names = [path.name for path in shard_paths(v2_root)]
    if [path.name for path in v1_paths] != v2_names:
        return [f"{v2_root}: shard names differ from {v1_root}"]
    for path in v1_paths:
        old = pq.read_table(path)
        new = pq.read_table(Path(v2_root) / PARQUET_DIR / path.name)
        if new.num_rows != old.num_rows:
            problems.append(f"{path.name}: {new.num_rows} rows vs {old.num_rows}")
            continue
        values = new[GENERIC_ID_FIELD]
        if values.null_count:
            problems.append(f"{path.name}: {values.null_count} rows without {GENERIC_ID_FIELD}")
        if not new.drop_columns([GENERIC_ID_FIELD, PROVENANCE_FIELD]).equals(old.drop_columns([PROVENANCE_FIELD])):
            problems.append(f"{path.name}: a copied column differs from v1")
        expected = [
            [*(pairs or []), (GENERIC_ID_FIELD, GENERIC_ID_PROVENANCE)] for pairs in old[PROVENANCE_FIELD].to_pylist()
        ]
        if new[PROVENANCE_FIELD].to_pylist() != expected:
            problems.append(f"{path.name}: provenance is not v1's plus the {GENERIC_ID_FIELD} entry")
    return problems


def duplicate_generic_ids(set_roots: Sequence[Path]) -> int:
    """How many identifiers written under the given v2 sets repeat an earlier one's canonical form."""
    seen: set[str] = set()
    duplicates = 0
    for root in set_roots:
        for path in shard_paths(root):
            for value in pq.read_table(path, columns=[GENERIC_ID_FIELD])[GENERIC_ID_FIELD].to_pylist():
                canonical = canonical_generic_id(value)
                duplicates += canonical in seen
                seen.add(canonical)
    return duplicates
