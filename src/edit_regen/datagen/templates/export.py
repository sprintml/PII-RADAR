"""Sharded parquet export: one worker per contiguous input range, explicit schema, resumable stats.

Both original inputs are language-shuffled, so contiguous shards are unbiased; each worker reads only its own byte
range (JSONL: OpenPII, Privy) or row groups (parquet: Privasis, Gretel), so nothing is pickled between processes and
the input is read once in aggregate.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow.parquet as pq

from ..common.hf_data import gretel_finance_train_path, openpii_train_path, privasis_corpus_path, privy_train_jsonl_path
from ..synth_profiles.writer import PARQUET_DIR, write_manifest
from .dataset import (
    BUILD_ARGS_NAME,
    DATASET_NAME,
    MANIFEST_NAME,
    STATS_SUFFIX,
    ShardTallies,
    arrow_schema,
    built_version,
    git_commit,
    run_shards,
    shard_stem,
    shard_writer,
    source_dir,
    stats_paths,
)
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
from .value_ids import VALUE_ID_SEMANTICS, assign_value_ids

SOURCES = (SOURCE_OPENPII, SOURCE_PRIVASIS, SOURCE_GRETEL_FINANCE, SOURCE_PRIVY)
# One JSON record per line, sharded by byte range; the other sources are parquet, sharded by row group.
JSONL_SOURCES = frozenset({SOURCE_OPENPII, SOURCE_PRIVY})
# v1 was only ever built from OpenPII and Privasis; the later sources have no v1 build.
V1_SOURCES = (SOURCE_OPENPII, SOURCE_PRIVASIS)
KEY_REPORT_NAME = "privasis_key_report.json"
BLOCK_SIZE = 64 << 20
PRIVASIS_COLUMNS = ("id", "record", "profile", "attributes", "record_tags")
COLUMNS_BY_PARQUET_SOURCE = {SOURCE_PRIVASIS: PRIVASIS_COLUMNS, SOURCE_GRETEL_FINANCE: GRETEL_COLUMNS}
PARQUET_BATCH_SIZE = 500
TOP_UNMAPPED_KEYS = 2_000
TEXT_NORMALIZATION_BY_SOURCE = {
    SOURCE_OPENPII: "none (upstream offsets are exact on the raw source_text)",
    SOURCE_PRIVASIS: "NFC + space/hyphen lookalike folding (src.common.value_patterns.normalize_text)",
    SOURCE_GRETEL_FINANCE: "none (upstream offsets are exact on the raw generated_text)",
    SOURCE_PRIVY: "the b'...' repr of XML traces unwrapped (offsets shifted by two); otherwise none",
}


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


def _jsonl_shard_ranges(path: Path, num_shards: int) -> list[ShardRange]:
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


def _parquet_shard_ranges(path: Path, num_shards: int) -> list[ShardRange]:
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
        return _jsonl_shard_ranges(path, num_shards)
    return _parquet_shard_ranges(path, num_shards)


def _iter_jsonl_rows(path: Path, shard: ShardRange) -> Iterator[tuple[int, dict[str, object]]]:
    with open(path, "rb") as fh:
        fh.seek(shard.byte_start)
        row_idx = shard.row_start
        while fh.tell() < shard.byte_end:
            line = fh.readline()
            if not line.strip():
                continue
            yield row_idx, json.loads(line)
            row_idx += 1


def _iter_parquet_group_rows(
    path: Path, shard: ShardRange, columns: Sequence[str]
) -> Iterator[tuple[int, dict[str, object]]]:
    parquet_file = pq.ParquetFile(path)
    row_idx = shard.row_start
    for group in range(shard.row_group_start, shard.row_group_end):
        for batch in parquet_file.iter_batches(batch_size=PARQUET_BATCH_SIZE, row_groups=[group],
                                               columns=list(columns)):
            for row in batch.to_pylist():
                yield row_idx, row
                row_idx += 1


def iter_source_rows(source: str, path: Path, shard: ShardRange) -> Iterator[tuple[int, dict[str, object]]]:
    if source in JSONL_SOURCES:
        return _iter_jsonl_rows(path, shard)
    return _iter_parquet_group_rows(path, shard, COLUMNS_BY_PARQUET_SOURCE[source])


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
class ShardStats(ShardTallies):
    """Everything the manifest needs from one shard, JSON-serializable and mergeable."""

    KEYS: ClassVar[tuple[str, ...]] = ("shard_index", "row_start", "row_end")
    # Stats files written before 2026-10-10 lack the two Gretel counters.
    OPTIONAL: ClassVar[frozenset[str]] = frozenset({"dropped_by_type", "added_by_type"})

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

    def counter_payload(self, name: str, counter: Counter[str]) -> dict[str, int]:
        if name == "unmapped_keys":
            return dict(counter.most_common(TOP_UNMAPPED_KEYS))
        return super().counter_payload(name, counter)


def _templatize(source: str, row: Mapping[str, object], row_idx: int, stats: ShardStats, version: int) -> TemplateRow | None:
    """One input row as a template row (with value ids from v3 on), or None when the adapter rejects it; the row's
    diagnostics go into `stats`."""
    if source == SOURCE_PRIVASIS:
        template_row, diagnostics = templatize_privasis(row, row_idx, version=version)
        stats.n_artifact_rows += int(diagnostics.artifact)
        stats.n_parse_failed += int(diagnostics.parse_failed)
        stats.mapped_keys.update(diagnostics.mapped_keys)
        stats.unmapped_keys.update(diagnostics.unmapped_keys)
        stats.many_hit_keys.update(diagnostics.many_hit_keys)
    else:
        # Only OpenPII's label map depends on the version; Gretel and Privy have no v1 or v2 build.
        if source == SOURCE_OPENPII:
            result = templatize_openpii(row, row_idx, version=version)
        elif source == SOURCE_GRETEL_FINANCE:
            result = templatize_gretel(row, row_idx)
        else:
            result = templatize_privy(row, row_idx)
        if isinstance(result, str):
            stats.reject_by_reason[result] += 1
            return None
        template_row = result
        stats.dropped_by_type.update(template_row.extra.get(DROPPED_EXTRA, {}))
        stats.added_by_type.update(template_row.extra.get(ADDED_EXTRA, {}))
    return assign_value_ids(template_row) if version >= TEMPLATE_VERSION_V3 else template_row


def stats_path(out_dir: Path, index: int, num_shards: int) -> Path:
    return Path(out_dir) / PARQUET_DIR / f"{shard_stem(index, num_shards)}{STATS_SUFFIX}"


def build_shard(task: ShardTask) -> ShardStats:
    """Write one parquet shard (and its JSONL mirror), returning and persisting its stats."""
    stem = shard_stem(task.shard.index, task.num_shards)
    stats = ShardStats(shard_index=task.shard.index, row_start=task.shard.row_start, row_end=task.shard.row_end)
    with shard_writer(task.out_dir, stem, arrow_schema(task.version), jsonl=task.jsonl) as writer:
        for row_idx, row in iter_source_rows(task.source, task.input_path, task.shard):
            if task.limit is not None and stats.n_rows >= task.limit:
                break
            template_row = _templatize(task.source, row, row_idx, stats, task.version)
            if template_row is None:
                continue
            stats.add_row(template_row)
            writer.write(template_row.as_dict())
    write_manifest(stats_path(task.out_dir, task.shard.index, task.num_shards), stats.as_dict())
    return stats


def _check_target(source: str, out_dir: Path, version: int) -> None:
    """Refuse a v1 build of a later source, and a directory that already holds a build of another version."""
    if version == TEMPLATE_VERSION_V1 and source not in V1_SOURCES:
        raise ValueError(f"{source} has no v1 build; v1 covers only {V1_SOURCES}")
    existing = built_version(out_dir)
    if existing is not None and existing != version:
        raise ValueError(f"{out_dir} holds a v{existing} build; refusing to write v{version} into it")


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
    on_shard: Callable[[ShardStats], None] | None = None,
    version: int = TEMPLATE_VERSION,
) -> list[ShardStats]:
    """Build the selected shards in a process pool; shards whose stats file exists are skipped unless overwritten.

    A directory that already holds a build of another template version is refused, so a v3 run can never stamp a
    v2 directory (its build arguments and manifest would be rewritten while its shards were skipped).
    """
    path = input_path_for(source)
    out_dir = source_dir(out_root, source)
    _check_target(source, out_dir, version)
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
    return run_shards(build_shard, tasks, workers=workers, order=lambda stats: stats.shard_index, on_result=on_shard)


def _manifest(source: str, build_args: Mapping[str, object], total: ShardStats, n_shards: int) -> dict[str, object]:
    version = int(build_args.get("template_version", TEMPLATE_VERSION_V2))
    manifest: dict[str, object] = {
        "dataset": DATASET_NAME,
        "source": source,
        "source_path": build_args["source_path"],
        "n_rows": total.n_rows,
        "num_shards": build_args["num_shards"],
        "n_shards_built": n_shards,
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
        "git_commit": git_commit(),
    }
    if version >= TEMPLATE_VERSION_V3:
        manifest["respelled_types"] = sorted(RESPELLED_TYPES)
        manifest["respelled_kept_labels"] = sorted(RESPELLED_KEPT_LABELS)
        manifest["value_id_semantics"] = VALUE_ID_SEMANTICS
    return manifest


def finalize(source: str, out_root: Path) -> dict[str, object]:
    """Aggregate the per-shard stats into `manifest.json` (and the key report for Privasis)."""
    out_dir = source_dir(out_root, source)
    build_args = json.loads((out_dir / BUILD_ARGS_NAME).read_text(encoding="utf-8"))
    shard_stats = [ShardStats.from_dict(json.loads(path.read_text(encoding="utf-8"))) for path in stats_paths(out_dir)]
    total = ShardStats()
    for stats in shard_stats:
        total.merge(stats)
    manifest = _manifest(source, build_args, total, len(shard_stats))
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
