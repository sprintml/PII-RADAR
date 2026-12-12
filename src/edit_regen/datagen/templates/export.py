"""Sharded parquet export: one worker per contiguous input range, explicit schema, resumable stats.

Both original inputs are language-shuffled, so contiguous shards are unbiased; each worker reads only its own byte
range (JSONL: OpenPII, Privy) or row groups (parquet: Privasis, Gretel), so nothing is pickled between processes and
the input is read once in aggregate.
"""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..common.hf_data import gretel_finance_train_path, openpii_train_path, privasis_corpus_path, privy_train_jsonl_path
from ..synth_profiles.writer import JSONL_DIR, PARQUET_COMPRESSION, PARQUET_DIR, write_manifest
from .gretel import ADDED_EXTRA, DROPPED_EXTRA, SOURCE_GRETEL_FINANCE, templatize_gretel
from .gretel import COLUMNS as GRETEL_COLUMNS
from .openpii import SOURCE_OPENPII, templatize_openpii
from .privasis import SOURCE_PRIVASIS, templatize_privasis
from .privy import SOURCE_PRIVY, templatize_privy
from .render import TemplateRow
from .types import (
    EMPLOYER_STEMS,
    PLACEHOLDER_FORMAT,
    PROMOTED_TYPE_BY_KEPT_LABEL,
    RESPELLED_KEPT_LABELS,
    RESPELLED_TYPES,
    TEMPLATE_TYPES,
    TEMPLATE_TYPES_V1,
    TEMPLATE_VERSION,
    TEMPLATE_VERSION_V1,
    TEMPLATE_VERSION_V2,
    TEMPLATE_VERSION_V3,
)
from .value_ids import VALUE_ID_FIELD, assign_value_ids

SOURCES = (SOURCE_OPENPII, SOURCE_PRIVASIS, SOURCE_GRETEL_FINANCE, SOURCE_PRIVY)
# One JSON record per line, sharded by byte range; the other sources are parquet, sharded by row group.
JSONL_SOURCES = frozenset({SOURCE_OPENPII, SOURCE_PRIVY})
DATASET_NAME = "dataset_templates"
MANIFEST_NAME = "manifest.json"
BUILD_ARGS_NAME = "build_args.json"
# A v1 manifest predates the `template_version` key.
UNVERSIONED_MANIFEST_VERSION = TEMPLATE_VERSION_V1
# v1 was only ever built from OpenPII and Privasis; the later sources have no v1 build.
V1_SOURCES = (SOURCE_OPENPII, SOURCE_PRIVASIS)
VALUE_ID_SEMANTICS = (
    "value_id (v3): spans and kept values with equal ids in one row hold the same underlying value, whatever its "
    "spelling; ids count from 1 by first appearance and are unique across kinds within the row."
)
KEY_REPORT_NAME = "privasis_key_report.json"
STATS_SUFFIX = ".stats.json"
ROW_GROUP_SIZE = 2_000
BLOCK_SIZE = 64 << 20
PRIVASIS_COLUMNS = ("id", "record", "profile", "attributes", "record_tags")
COLUMNS_BY_PARQUET_SOURCE = {SOURCE_PRIVASIS: PRIVASIS_COLUMNS, SOURCE_GRETEL_FINANCE: GRETEL_COLUMNS}
PRIVASIS_BATCH_SIZE = 500
TOP_UNMAPPED_KEYS = 2_000
TEXT_NORMALIZATION_BY_SOURCE = {
    SOURCE_OPENPII: "none (upstream offsets are exact on the raw source_text)",
    SOURCE_PRIVASIS: "NFC + space/hyphen lookalike folding (src.common.value_patterns.normalize_text)",
    SOURCE_GRETEL_FINANCE: "none (upstream offsets are exact on the raw generated_text)",
    SOURCE_PRIVY: "the b'...' repr of XML traces unwrapped (offsets shifted by two); otherwise none",
}


def arrow_schema(version: int = TEMPLATE_VERSION) -> pa.Schema:
    """The one schema every shard of a template version is written with; list columns are never null.

    v3 adds `value_id` as the last field of the span and kept structs; v1 and v2 share the older layout.
    """
    value_id = [(VALUE_ID_FIELD, pa.int16())] if version >= TEMPLATE_VERSION_V3 else []
    span_struct = pa.struct(
        [
            ("start", pa.int32()),
            ("end", pa.int32()),
            ("type", pa.string()),
            ("source_label", pa.string()),
            ("value", pa.string()),
            ("persona", pa.int16()),
            *value_id,
        ]
    )
    kept_struct = pa.struct(
        [
            ("start", pa.int32()),
            ("end", pa.int32()),
            ("label", pa.string()),
            ("value", pa.string()),
            ("persona", pa.int16()),
            *value_id,
        ]
    )
    unlocated_struct = pa.struct([("key", pa.string()), ("type", pa.string()), ("value", pa.string())])
    return pa.schema(
        [
            ("source", pa.string()),
            ("source_id", pa.string()),
            ("row_idx", pa.int64()),
            ("language", pa.string()),
            ("script", pa.string()),
            ("template", pa.string()),
            ("spans", pa.list_(span_struct)),
            ("kept_pii", pa.list_(kept_struct)),
            ("unlocated", pa.list_(unlocated_struct)),
            ("possible_leak", pa.bool_()),
            ("n_masked", pa.int32()),
        ]
    )


def shard_stem(index: int, num_shards: int) -> str:
    return f"part-{index:05d}-of-{num_shards:05d}"


def source_dir(out_root: Path, source: str) -> Path:
    return Path(out_root) / source


def input_path_for(source: str) -> Path:
    if source == SOURCE_OPENPII:
        return openpii_train_path()
    if source == SOURCE_PRIVASIS:
        return privasis_corpus_path()
    if source == SOURCE_GRETEL_FINANCE:
        return gretel_finance_train_path()
    if source == SOURCE_PRIVY:
        path = privy_train_jsonl_path()
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; run `python -m src.edit_regen.datagen.commands.build_templates prepare-privy` first"
            )
        return path
    raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")


@dataclass(frozen=True)
class ShardRange:
    """A contiguous slice of the input: bytes for a JSONL file, row groups for a parquet file."""

    index: int
    row_start: int
    row_end: int
    byte_start: int = -1
    byte_end: int = -1
    row_group_start: int = -1
    row_group_end: int = -1

    @property
    def n_rows(self) -> int:
        return self.row_end - self.row_start


def _newline_offsets(path: Path) -> np.ndarray:
    """Absolute byte offsets of every newline; one sequential pass in 64 MB blocks."""
    offsets: list[np.ndarray] = []
    position = 0
    with open(path, "rb") as fh:
        while block := fh.read(BLOCK_SIZE):
            array = np.frombuffer(block, dtype=np.uint8)
            offsets.append(np.flatnonzero(array == ord("\n")) + position)
            position += len(block)
    if not offsets:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate(offsets).astype(np.int64)


def openpii_shard_ranges(path: Path, num_shards: int) -> list[ShardRange]:
    """Equal row-count byte ranges of the JSONL file; a trailing line without a newline still counts."""
    newlines = _newline_offsets(path)
    size = Path(path).stat().st_size
    line_ends = newlines + 1
    if size > 0 and (len(line_ends) == 0 or line_ends[-1] != size):
        line_ends = np.append(line_ends, size)
    n_rows = len(line_ends)
    line_starts = np.concatenate([[0], line_ends[:-1]]) if n_rows else np.zeros(0, dtype=np.int64)
    ranges: list[ShardRange] = []
    for index in range(num_shards):
        row_start = index * n_rows // num_shards
        row_end = (index + 1) * n_rows // num_shards
        byte_start = int(line_starts[row_start]) if row_start < n_rows else size
        byte_end = int(line_ends[row_end - 1]) if row_end > row_start else byte_start
        ranges.append(ShardRange(index, row_start, row_end, byte_start=byte_start, byte_end=byte_end))
    return ranges


def privasis_shard_ranges(path: Path, num_shards: int) -> list[ShardRange]:
    """Row-group aligned ranges; shard `i` owns row groups `[i*G/n, (i+1)*G/n)`."""
    metadata = pq.ParquetFile(path).metadata
    n_groups = metadata.num_row_groups
    if num_shards > n_groups:
        raise ValueError(f"{num_shards} shards exceed the {n_groups} row groups of {path}")
    group_rows = [metadata.row_group(g).num_rows for g in range(n_groups)]
    group_starts = np.concatenate([[0], np.cumsum(group_rows)]).astype(int)
    ranges: list[ShardRange] = []
    for index in range(num_shards):
        rg_start = index * n_groups // num_shards
        rg_end = (index + 1) * n_groups // num_shards
        ranges.append(
            ShardRange(index, int(group_starts[rg_start]), int(group_starts[rg_end]),
                       row_group_start=rg_start, row_group_end=rg_end)
        )
    return ranges


def shard_ranges(source: str, path: Path, num_shards: int) -> list[ShardRange]:
    if source in JSONL_SOURCES:
        return openpii_shard_ranges(path, num_shards)
    return privasis_shard_ranges(path, num_shards)


def iter_openpii_rows(path: Path, shard: ShardRange) -> Iterator[tuple[int, dict[str, object]]]:
    with open(path, "rb") as fh:
        fh.seek(shard.byte_start)
        row_idx = shard.row_start
        while fh.tell() < shard.byte_end:
            line = fh.readline()
            if not line.strip():
                continue
            yield row_idx, json.loads(line)
            row_idx += 1


def iter_parquet_group_rows(
    path: Path, shard: ShardRange, columns: Sequence[str]
) -> Iterator[tuple[int, dict[str, object]]]:
    parquet_file = pq.ParquetFile(path)
    row_idx = shard.row_start
    for group in range(shard.row_group_start, shard.row_group_end):
        for batch in parquet_file.iter_batches(batch_size=PRIVASIS_BATCH_SIZE, row_groups=[group],
                                               columns=list(columns)):
            for row in batch.to_pylist():
                yield row_idx, row
                row_idx += 1


def iter_privasis_rows(path: Path, shard: ShardRange) -> Iterator[tuple[int, dict[str, object]]]:
    return iter_parquet_group_rows(path, shard, PRIVASIS_COLUMNS)


def iter_source_rows(source: str, path: Path, shard: ShardRange) -> Iterator[tuple[int, dict[str, object]]]:
    if source in JSONL_SOURCES:
        return iter_openpii_rows(path, shard)
    return iter_parquet_group_rows(path, shard, COLUMNS_BY_PARQUET_SOURCE[source])


@dataclass(frozen=True)
class ShardTask:
    source: str
    input_path: Path
    out_dir: Path
    shard: ShardRange
    num_shards: int
    limit: int | None = None
    jsonl: bool = True
    version: int = TEMPLATE_VERSION


@dataclass
class ShardStats:
    """Everything the manifest needs from one shard, JSON-serializable and mergeable."""

    shard_index: int = -1
    row_start: int = 0
    row_end: int = 0
    n_rows: int = 0
    count_by_type: Counter[str] = field(default_factory=Counter)
    kept_label_counts: Counter[str] = field(default_factory=Counter)
    unlocated_by_type: Counter[str] = field(default_factory=Counter)
    n_possible_leak: int = 0
    reject_by_reason: Counter[str] = field(default_factory=Counter)
    n_artifact_rows: int = 0
    n_parse_failed: int = 0
    mapped_keys: Counter[str] = field(default_factory=Counter)
    unmapped_keys: Counter[str] = field(default_factory=Counter)
    many_hit_keys: Counter[str] = field(default_factory=Counter)
    # Gretel: upstream spans dropped as implausible for their type, and spans added for repeats / respellings.
    dropped_by_type: Counter[str] = field(default_factory=Counter)
    added_by_type: Counter[str] = field(default_factory=Counter)

    def add_row(self, row: TemplateRow) -> None:
        self.n_rows += 1
        self.count_by_type.update(str(span["type"]) for span in row.spans)
        self.kept_label_counts.update(str(span["label"]) for span in row.kept_pii)
        self.unlocated_by_type.update(entry["type"] for entry in row.unlocated)
        self.n_possible_leak += int(row.possible_leak)

    def merge(self, other: ShardStats) -> None:
        self.n_rows += other.n_rows
        self.n_possible_leak += other.n_possible_leak
        self.n_artifact_rows += other.n_artifact_rows
        self.n_parse_failed += other.n_parse_failed
        for name in ("count_by_type", "kept_label_counts", "unlocated_by_type", "reject_by_reason",
                     "mapped_keys", "unmapped_keys", "many_hit_keys", "dropped_by_type", "added_by_type"):
            getattr(self, name).update(getattr(other, name))

    def as_dict(self) -> dict[str, object]:
        payload = asdict(self)
        for name in ("count_by_type", "kept_label_counts", "unlocated_by_type", "reject_by_reason",
                     "mapped_keys", "many_hit_keys", "dropped_by_type", "added_by_type"):
            payload[name] = dict(sorted(getattr(self, name).items()))
        payload["unmapped_keys"] = dict(self.unmapped_keys.most_common(TOP_UNMAPPED_KEYS))
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ShardStats:
        stats = cls(
            shard_index=int(payload["shard_index"]), row_start=int(payload["row_start"]),
            row_end=int(payload["row_end"]), n_rows=int(payload["n_rows"]),
            n_possible_leak=int(payload["n_possible_leak"]), n_artifact_rows=int(payload["n_artifact_rows"]),
            n_parse_failed=int(payload["n_parse_failed"]),
        )
        for name in ("count_by_type", "kept_label_counts", "unlocated_by_type", "reject_by_reason",
                     "mapped_keys", "unmapped_keys", "many_hit_keys"):
            getattr(stats, name).update({str(k): int(v) for k, v in dict(payload[name]).items()})
        # Stats files written before 2026-10-10 lack the two Gretel counters.
        for name in ("dropped_by_type", "added_by_type"):
            getattr(stats, name).update({str(k): int(v) for k, v in dict(payload.get(name, {})).items()})
        return stats


# Sources whose adapter returns a rejection code instead of a row it cannot build.
REJECTING_TEMPLATIZERS: Mapping[str, Callable[[Mapping[str, object], int], TemplateRow | str]] = {
    SOURCE_OPENPII: templatize_openpii,
    SOURCE_GRETEL_FINANCE: templatize_gretel,
    SOURCE_PRIVY: templatize_privy,
}


def _templatize(
    source: str, row: Mapping[str, object], row_idx: int, stats: ShardStats, version: int = TEMPLATE_VERSION
) -> TemplateRow | None:
    templatize = REJECTING_TEMPLATIZERS.get(source)
    if templatize is not None:
        # Only OpenPII's label map depends on the version; Gretel and Privy have no v1 or v2 build.
        if source == SOURCE_OPENPII:
            result = templatize_openpii(row, row_idx, version=version)
        else:
            result = templatize(row, row_idx)
        if isinstance(result, str):
            stats.reject_by_reason[result] += 1
            return None
        template_row = result
        stats.dropped_by_type.update(template_row.extra.get(DROPPED_EXTRA, {}))
        stats.added_by_type.update(template_row.extra.get(ADDED_EXTRA, {}))
    else:
        template_row, diagnostics = templatize_privasis(row, row_idx, version=version)
        stats.n_artifact_rows += int(diagnostics.artifact)
        stats.n_parse_failed += int(diagnostics.parse_failed)
        stats.mapped_keys.update(diagnostics.mapped_keys)
        stats.unmapped_keys.update(diagnostics.unmapped_keys)
        stats.many_hit_keys.update(diagnostics.many_hit_keys)
    return assign_value_ids(template_row) if version >= TEMPLATE_VERSION_V3 else template_row


def stats_path(out_dir: Path, index: int, num_shards: int) -> Path:
    return Path(out_dir) / PARQUET_DIR / f"{shard_stem(index, num_shards)}{STATS_SUFFIX}"


def build_shard(task: ShardTask) -> ShardStats:
    """Write one parquet shard (and its JSONL mirror), returning and persisting its stats."""
    schema = arrow_schema(task.version)
    stem = shard_stem(task.shard.index, task.num_shards)
    parquet_path = Path(task.out_dir) / PARQUET_DIR / f"{stem}.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    stats = ShardStats(shard_index=task.shard.index, row_start=task.shard.row_start, row_end=task.shard.row_end)
    jsonl_fh = None
    if task.jsonl:
        jsonl_path = Path(task.out_dir) / JSONL_DIR / f"{stem}.jsonl.gz"
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_fh = gzip.open(jsonl_path, "wt", encoding="utf-8", compresslevel=6)
    buffer: list[dict[str, object]] = []
    with pq.ParquetWriter(parquet_path, schema, compression=PARQUET_COMPRESSION, use_dictionary=True) as writer:
        for row_idx, row in iter_source_rows(task.source, task.input_path, task.shard):
            if task.limit is not None and stats.n_rows >= task.limit:
                break
            template_row = _templatize(task.source, row, row_idx, stats, task.version)
            if template_row is None:
                continue
            stats.add_row(template_row)
            payload = template_row.as_dict()
            buffer.append(payload)
            if jsonl_fh is not None:
                jsonl_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            if len(buffer) >= ROW_GROUP_SIZE:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
    if jsonl_fh is not None:
        jsonl_fh.close()
    write_manifest(stats_path(task.out_dir, task.shard.index, task.num_shards), stats.as_dict())
    return stats


def build(
    source: str,
    out_root: Path,
    *,
    num_shards: int = 32,
    workers: int = 32,
    shard_indices: Sequence[int] | None = None,
    limit_per_shard: int | None = None,
    jsonl: bool = True,
    overwrite: bool = False,
    input_path: Path | None = None,
    on_shard: Callable[[ShardStats], None] | None = None,
    version: int = TEMPLATE_VERSION,
) -> list[ShardStats]:
    """Build the selected shards in a process pool; shards whose stats file exists are skipped unless overwritten.

    A directory that already holds a build of another template version is refused, so a v3 run can never stamp a
    v2 directory (its build arguments and manifest would be rewritten while its shards were skipped).
    """
    path = Path(input_path) if input_path is not None else input_path_for(source)
    out_dir = source_dir(out_root, source)
    if version == TEMPLATE_VERSION_V1 and source not in V1_SOURCES:
        raise ValueError(f"{source} has no v1 build; v1 covers only {V1_SOURCES}")
    existing = built_version(out_dir)
    if existing is not None and existing != version:
        raise ValueError(f"{out_dir} holds a v{existing} build; refusing to write v{version} into it")
    out_dir.mkdir(parents=True, exist_ok=True)
    ranges = shard_ranges(source, path, num_shards)
    wanted = set(shard_indices) if shard_indices is not None else set(range(num_shards))
    tasks = [
        ShardTask(source, path, out_dir, shard, num_shards, limit_per_shard, jsonl, version)
        for shard in ranges
        if shard.index in wanted and (overwrite or not stats_path(out_dir, shard.index, num_shards).exists())
    ]
    write_manifest(
        out_dir / BUILD_ARGS_NAME,
        {
            "source": source, "source_path": str(path), "num_shards": num_shards, "jsonl": jsonl,
            "limit_per_shard": limit_per_shard, "template_version": version,
            "shard_ranges": [asdict(shard) for shard in ranges],
        },
    )
    results: list[ShardStats] = []
    if not tasks:
        return results
    if workers <= 1 or len(tasks) == 1:
        for task in tasks:
            stats = build_shard(task)
            results.append(stats)
            if on_shard is not None:
                on_shard(stats)
        return results
    with mp.get_context("fork").Pool(min(workers, len(tasks))) as pool:
        for stats in pool.imap_unordered(build_shard, tasks):
            results.append(stats)
            if on_shard is not None:
                on_shard(stats)
    return sorted(results, key=lambda s: s.shard_index)


def built_version(out_dir: Path) -> int | None:
    """The template version a source directory was built as: its manifest's, else its build arguments'; None
    when nothing was built there yet. A v1 manifest has no version key; build arguments without one predate v3."""
    manifest_path = Path(out_dir) / MANIFEST_NAME
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return int(manifest.get("template_version", UNVERSIONED_MANIFEST_VERSION))
    args_path = Path(out_dir) / BUILD_ARGS_NAME
    if args_path.exists():
        return int(json.loads(args_path.read_text(encoding="utf-8")).get("template_version", TEMPLATE_VERSION_V2))
    return None


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return ""


def load_shard_stats(out_dir: Path) -> list[ShardStats]:
    paths = sorted(Path(out_dir).glob(f"{PARQUET_DIR}/*{STATS_SUFFIX}"))
    return [ShardStats.from_dict(json.loads(path.read_text(encoding="utf-8"))) for path in paths]


def finalize(source: str, out_root: Path) -> dict[str, object]:
    """Aggregate the per-shard stats into `manifest.json` (and the key report for Privasis)."""
    out_dir = source_dir(out_root, source)
    build_args = json.loads((out_dir / BUILD_ARGS_NAME).read_text(encoding="utf-8"))
    version = int(build_args.get("template_version", TEMPLATE_VERSION_V2))
    shard_stats = load_shard_stats(out_dir)
    total = ShardStats()
    for stats in shard_stats:
        total.merge(stats)
    manifest: dict[str, object] = {
        "dataset": DATASET_NAME,
        "source": source,
        "source_path": build_args["source_path"],
        "n_rows": total.n_rows,
        "num_shards": build_args["num_shards"],
        "n_shards_built": len(shard_stats),
        "shard_ranges": build_args["shard_ranges"],
        "columns": arrow_schema(version).names,
        "placeholder_format": PLACEHOLDER_FORMAT,
        "template_version": version,
        "template_types": list(TEMPLATE_TYPES_V1 if version == TEMPLATE_VERSION_V1 else TEMPLATE_TYPES),
        **({} if version == TEMPLATE_VERSION_V1 else {
            "promoted_kept_labels": dict(PROMOTED_TYPE_BY_KEPT_LABEL),
            "employer_stems": sorted(EMPLOYER_STEMS),
        }),
        "count_by_type": dict(sorted(total.count_by_type.items())),
        "kept_label_counts": dict(sorted(total.kept_label_counts.items())),
        "unlocated_by_type": dict(sorted(total.unlocated_by_type.items())),
        "n_possible_leak": total.n_possible_leak,
        "reject_by_reason": dict(sorted(total.reject_by_reason.items())),
        "dropped_spans_by_type": dict(sorted(total.dropped_by_type.items())),
        "added_spans_by_type": dict(sorted(total.added_by_type.items())),
        "n_artifact_rows": total.n_artifact_rows,
        "n_parse_failed": total.n_parse_failed,
        "text_normalization": TEXT_NORMALIZATION_BY_SOURCE[source],
        "build_args": {k: v for k, v in build_args.items() if k != "shard_ranges"},
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
    }
    if version >= TEMPLATE_VERSION_V3:
        manifest["respelled_types"] = sorted(RESPELLED_TYPES)
        manifest["respelled_kept_labels"] = sorted(RESPELLED_KEPT_LABELS)
        manifest["value_id_semantics"] = VALUE_ID_SEMANTICS
    write_manifest(out_dir / MANIFEST_NAME, manifest)
    if source == SOURCE_PRIVASIS:
        write_manifest(
            out_dir / KEY_REPORT_NAME,
            {
                "mapped_keys": dict(total.mapped_keys.most_common()),
                "unmapped_keys": dict(total.unmapped_keys.most_common(TOP_UNMAPPED_KEYS)),
                "many_hit_keys": dict(total.many_hit_keys.most_common()),
            },
        )
    return manifest
