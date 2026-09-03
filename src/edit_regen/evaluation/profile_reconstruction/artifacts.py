"""On-disk contracts for the two-phase profile-reconstruction evaluation.

The GPU phase writes Arrow shards plus a manifest; the CPU phase reads them and
writes CSVs.  Keeping both sides of every contract in one module means the
schema, the directory layout, and the manifest keys cannot drift apart.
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


MANIFEST_FILENAME = "manifest.json"
DECODE_DIRNAME = "decode"
METRICS_DIRNAME = "metrics"
INSTRUCTIONS_FILENAME = "REPORT_INSTRUCTIONS.md"
ARTIFACT_SCHEMA_VERSION = 1

# Route names are part of the artifact contract: the CPU phase groups by them
# and the report instructions refer to them by name.
ROUTE_POSTERIOR_MEAN = "posterior_mean"
ROUTE_POSTERIOR_DRAW = "posterior_draw"
ROUTE_SHUFFLED_POSTERIOR_MEAN = "shuffled_posterior_mean"
ROUTE_DETERMINISTIC = "deterministic"
ROUTE_SHUFFLED_DETERMINISTIC = "shuffled_deterministic"

NO_DRAW = -1


def routes_schema() -> pa.Schema:
    """Return the per-(profile, route) decode schema."""
    return pa.schema(
        [
            pa.field("global_row", pa.uint32(), nullable=False),
            pa.field("source_index", pa.uint32(), nullable=False),
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("route", pa.string(), nullable=False),
            pa.field("draw_index", pa.int8(), nullable=False),
            pa.field("length", pa.uint32(), nullable=False),
            pa.field("target_ids", pa.list_(pa.uint32()), nullable=False),
            pa.field("predicted_ids", pa.list_(pa.uint32()), nullable=False),
            pa.field("profile_token_roles", pa.list_(pa.uint8()), nullable=False),
            pa.field("profile_field_ids", pa.list_(pa.int8()), nullable=False),
            pa.field("token_ce_sum", pa.float64(), nullable=False),
            pa.field("token_count", pa.uint32(), nullable=False),
        ]
    )


def posterior_schema() -> pa.Schema:
    """Return the per-profile posterior schema (variational runs only)."""
    return pa.schema(
        [
            pa.field("global_row", pa.uint32(), nullable=False),
            pa.field("source_index", pa.uint32(), nullable=False),
            pa.field("posterior_mean", pa.list_(pa.float32()), nullable=False),
            pa.field(
                "posterior_log_variance", pa.list_(pa.float32()), nullable=False
            ),
        ]
    )


def retrieval_schema() -> pa.Schema:
    """Return the cross-loss retrieval probe schema, one row per cohort member."""
    return pa.schema(
        [
            pa.field("row", pa.uint32(), nullable=False),
            pa.field("source_index", pa.uint32(), nullable=False),
            pa.field("value_cross_entropy", pa.list_(pa.float64()), nullable=False),
        ]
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

    def write(self, columns: Mapping[str, Sequence[Any]]) -> None:
        missing = [name for name in self.schema.names if name not in columns]
        if missing:
            raise KeyError(f"decode batch is missing {missing}")
        batch = pa.record_batch(
            [pa.array(columns[name], type=field.type) for name, field in
             zip(self.schema.names, self.schema, strict=True)],
            schema=self.schema,
        )
        self._writer.write_batch(batch)
        self.rows += batch.num_rows

    def close(self) -> None:
        self._writer.close()
        self._handle.close()
        # Promote atomically so a killed worker never leaves a half shard that
        # the CPU phase would silently read as complete.
        os.replace(self._temporary, self.path)

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, *exception: Any) -> None:
        if exception[0] is None:
            self.close()
        else:
            self._writer.close()
            self._handle.close()
            self._temporary.unlink(missing_ok=True)


def shard_path(run_dir: Path, kind: str, rank: int) -> Path:
    return Path(run_dir) / DECODE_DIRNAME / f"{kind}-shard-{int(rank):03d}.arrow"


def read_shards(run_dir: Path, kind: str) -> Iterator[pa.RecordBatch]:
    """Yield every record batch of one artifact kind in shard order."""
    directory = Path(run_dir) / DECODE_DIRNAME
    paths = sorted(directory.glob(f"{kind}-shard-*.arrow"))
    if not paths:
        raise FileNotFoundError(
            f"No {kind!r} shards under {directory}. Run the decode phase first."
        )
    for path in paths:
        with pa.memory_map(str(path), "r") as source:
            reader = ipc.open_file(source)
            for index in range(reader.num_record_batches):
                yield reader.get_batch(index)


def has_shards(run_dir: Path, kind: str) -> bool:
    directory = Path(run_dir) / DECODE_DIRNAME
    return any(directory.glob(f"{kind}-shard-*.arrow"))


def git_commit() -> str | None:
    """Return the current commit, or None outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[4],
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


def write_manifest(run_dir: Path, payload: Mapping[str, Any]) -> Path:
    return write_json(Path(run_dir) / MANIFEST_FILENAME, payload)


def shard_manifest_path(run_dir: Path, rank: int) -> Path:
    return Path(run_dir) / DECODE_DIRNAME / f"manifest-shard-{int(rank):03d}.json"


def read_manifest(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / MANIFEST_FILENAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"No {MANIFEST_FILENAME} in {run_dir}. Run the decode phase first."
        ) from error
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not contain a manifest object")
    version = payload.get("artifact_schema_version")
    if version != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"{path} has artifact schema version {version!r}, "
            f"expected {ARTIFACT_SCHEMA_VERSION}"
        )
    return payload


def merge_shard_manifests(run_dir: Path) -> dict[str, Any]:
    """Combine per-rank manifests into the run manifest.

    Each decode worker writes ``manifest-shard-NNN.json``; the CPU phase merges
    them so a sharded array and a single-process run produce the same manifest.
    """
    directory = Path(run_dir) / DECODE_DIRNAME
    paths = sorted(directory.glob("manifest-shard-*.json"))
    if not paths:
        raise FileNotFoundError(f"No shard manifests under {directory}")
    shards = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    head = dict(shards[0])
    for key in ("shard_rank", "shard_start", "shard_stop", "profiles", "slurm_job_id"):
        head.pop(key, None)
    invariant = (
        "experiment_name",
        "checkpoint_path",
        "checkpoint_sha256",
        "routes",
        "seed",
        "latent_dim",
        "latent_slots",
        "latent_width",
        "variational",
        "shard_count",
        "cache_manifest_sha256",
    )
    for shard in shards[1:]:
        divergent = [key for key in invariant if shard.get(key) != head.get(key)]
        if divergent:
            raise ValueError(
                f"decode shards disagree on {divergent}; re-run the decode phase"
            )
    if len(shards) != int(head.get("shard_count", len(shards))):
        raise ValueError(
            f"expected {head.get('shard_count')} decode shards, found {len(shards)}"
        )
    head["artifact_schema_version"] = ARTIFACT_SCHEMA_VERSION
    head["profiles"] = sum(int(shard["profiles"]) for shard in shards)
    head["slurm_job_ids"] = [
        shard.get("slurm_job_id") for shard in shards if shard.get("slurm_job_id")
    ]
    head["decode_seconds"] = max(float(shard["decode_seconds"]) for shard in shards)
    return head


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
    "ARTIFACT_SCHEMA_VERSION",
    "DECODE_DIRNAME",
    "INSTRUCTIONS_FILENAME",
    "MANIFEST_FILENAME",
    "METRICS_DIRNAME",
    "NO_DRAW",
    "ROUTE_DETERMINISTIC",
    "ROUTE_POSTERIOR_DRAW",
    "ROUTE_POSTERIOR_MEAN",
    "ROUTE_SHUFFLED_DETERMINISTIC",
    "ROUTE_SHUFFLED_POSTERIOR_MEAN",
    "ShardWriter",
    "git_commit",
    "has_shards",
    "merge_shard_manifests",
    "posterior_schema",
    "read_manifest",
    "read_shards",
    "retrieval_schema",
    "routes_schema",
    "shard_manifest_path",
    "shard_path",
    "write_csv",
    "write_json",
    "write_manifest",
]
