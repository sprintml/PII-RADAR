"""On-disk contracts for the two-phase profile-reconstruction evaluation.

The GPU phase writes Arrow shards plus a manifest; the CPU phase reads them and
writes CSVs.  Keeping both sides of every contract in one module means the
schema, the directory layout, and the manifest keys cannot drift apart.

Shards live under ``decode/<decode_spec_id>/``.  The spec id is a digest of
everything that decides what a decode *is* — checkpoint, cache, routes, seed,
latent topology, cohort, shard count, batch size, tokenizer, tasks — so ranks
that were launched as separate jobs, with no coordinator between them, all
derive the same directory without agreeing on anything at runtime, while a run
with any different input is physically unable to land in the same place.  Two
attempts can no longer interleave their shards under one set of reused
filenames.

Each rank publishes its shards and its manifest as one transaction, and the
manifest enumerates every file it published with a row count, a byte count and
a SHA-256.  :func:`merge_shard_manifests` re-derives the whole run from those
records: the exact rank set, the exact shard bounds, and every declared file's
observed identity.  Anything it cannot account for — a missing rank, a stale
file, a changed byte — fails closed rather than being reduced into metrics.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa

from ..artifact_io import (
    ArtifactDescriptor,
    BundleTransaction,
    ShardWriter,
    canonical_sha256,
    copy_document,
    git_commit,
    read_shard_batches,
    sha256_path,
    shard_row_count,
    write_csv,
    write_json,
)


MANIFEST_FILENAME = "manifest.json"
DECODE_DIRNAME = "decode"
METRICS_DIRNAME = "metrics"
INSTRUCTIONS_FILENAME = "REPORT_INSTRUCTIONS.md"
ARTIFACT_SCHEMA_VERSION = 2

# Directory names use a prefix of the digest: long enough that a collision is
# not a practical concern, short enough to type. The full id lives in every
# manifest.
SPEC_ID_PREFIX_LENGTH = 16

# Route names are part of the artifact contract: the CPU phase groups by them
# and the report instructions refer to them by name.
ROUTE_POSTERIOR_MEAN = "posterior_mean"
ROUTE_POSTERIOR_DRAW = "posterior_draw"
ROUTE_SHUFFLED_POSTERIOR_MEAN = "shuffled_posterior_mean"
ROUTE_DETERMINISTIC = "deterministic"
ROUTE_SHUFFLED_DETERMINISTIC = "shuffled_deterministic"

NO_DRAW = -1

KIND_ROUTES = "routes"
KIND_POSTERIOR = "posterior"
KIND_RETRIEVAL = "retrieval"

# Fields that decide what this decode *is*. Every rank computes the same digest
# from its own composed config, so the attempt directory needs no coordinator.
# Deliberately absent: shard_rank, bounds, job ids, timings, GPU memory, the
# checkpoint *path*, worker counts — none of them change the result.
SPEC_KEYS = (
    "artifact_schema_version",
    "experiment_name",
    "checkpoint_sha256",
    "cache_manifest_sha256",
    "profile_keys",
    "routes",
    "variational",
    "latent_dim",
    "latent_slots",
    "latent_width",
    "encoder_output_slots",
    "seed",
    "requested_profiles",
    "heldout_split_rows",
    "total_profiles",
    "shard_count",
    "batch_size",
    "conditioning_cohort_size",
    "decoder_tokenizer",
    "eval_tasks",
)

# Every shard of one run must agree on these. This is the spec plus the facts a
# spec id cannot bind: the checkpoint's path, and the commit that produced the
# shard. Ranks decoded from different commits are a stale-shard hazard even when
# every scientific input matches, so they fail closed rather than merging.
INVARIANT_KEYS = (*SPEC_KEYS, "decode_spec_id", "checkpoint_path", "git_commit")

# Recorded per shard, never merged into the run manifest as-is.
_SHARD_KEYS = (
    "shard_rank",
    "shard_start",
    "shard_stop",
    "profiles",
    "slurm_job_id",
    "decode_seconds",
    "maximum_gpu_memory_mib",
    "files",
    "retrieval",
)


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


def shard_bounds(total: int, rank: int, world_size: int) -> tuple[int, int]:
    """Split ``total`` rows into contiguous, evenly sized shards.

    Lives here rather than beside the decode loop because the merge has to
    recompute the bounds it expects, which is a stronger check than asking the
    shards whether they happen to be contiguous.
    """
    base, remainder = divmod(int(total), int(world_size))
    start = rank * base + min(rank, remainder)
    return start, start + base + int(rank < remainder)


def decode_spec_id(spec: Mapping[str, Any]) -> str:
    """Digest the fields that define one decode attempt."""
    missing = [key for key in SPEC_KEYS if key not in spec]
    if missing:
        raise KeyError(f"the decode spec is missing {missing}")
    return canonical_sha256({key: spec[key] for key in SPEC_KEYS})


def shard_name(kind: str, rank: int) -> str:
    return f"{kind}-shard-{int(rank):03d}.arrow"


def manifest_name(rank: int) -> str:
    return f"manifest-shard-{int(rank):03d}.json"


def decode_root(run_dir: Path) -> Path:
    return Path(run_dir) / DECODE_DIRNAME


def decode_dir(run_dir: Path, spec_id: str) -> Path:
    """Return the attempt directory one decode spec owns."""
    return decode_root(run_dir) / str(spec_id)[:SPEC_ID_PREFIX_LENGTH]


def decode_bundle(decode_directory: Path, rank: int) -> BundleTransaction:
    """Open the publication transaction for one rank's decode artifacts."""
    return BundleTransaction(
        Path(decode_directory), staging_tag=f"rank{int(rank):03d}"
    )


def shard_path(decode_directory: Path, kind: str, rank: int) -> Path:
    return Path(decode_directory) / shard_name(kind, rank)


def shard_manifest_path(decode_directory: Path, rank: int) -> Path:
    return Path(decode_directory) / manifest_name(rank)


def resolve_decode_dir(run_dir: Path, *, spec_id: str | None = None) -> Path:
    """Find the attempt directory the metrics phase should read."""
    root = decode_root(run_dir)
    if spec_id is not None:
        directory = decode_dir(run_dir, spec_id)
        if not any(directory.glob("manifest-shard-*.json")):
            raise FileNotFoundError(
                f"No decode shard manifests under {directory} for spec "
                f"{spec_id!r}. Run the decode phase first."
            )
        return directory
    if not root.is_dir():
        raise FileNotFoundError(
            f"No decode shard manifests under {root}. Run the decode phase first."
        )
    candidates = sorted(
        child
        for child in root.iterdir()
        if child.is_dir()
        and not child.name.startswith(".")
        and any(child.glob("manifest-shard-*.json"))
    )
    if not candidates:
        if any(root.glob("manifest-shard-*.json")):
            raise ValueError(
                f"{root} holds shard manifests directly, which is the "
                f"superseded v1 artifact layout. Artifact schema "
                f"{ARTIFACT_SCHEMA_VERSION} publishes each attempt under "
                f"{DECODE_DIRNAME}/<decode_spec_id>/; re-run the decode phase."
            )
        raise FileNotFoundError(
            f"No decode shard manifests under {root}. Run the decode phase first."
        )
    if len(candidates) > 1:
        names = ", ".join(child.name for child in candidates)
        raise ValueError(
            f"{root} holds {len(candidates)} decode attempts ({names}). Pass "
            "--decode-spec-id to name the one to reduce."
        )
    return candidates[0]


def read_shards(decode_directory: Path, kind: str) -> Iterator[pa.RecordBatch]:
    """Yield every record batch of one artifact kind in shard order."""
    directory = Path(decode_directory)
    try:
        yield from read_shard_batches(directory, f"{kind}-shard-*.arrow")
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"No {kind!r} shards under {directory}. Run the decode phase first."
        ) from error


def manifest_has_kind(manifest: Mapping[str, Any], kind: str) -> bool:
    """Report whether the verified inventory contains one artifact kind.

    The metrics phase asks this instead of globbing, so a stale file that no
    shard declared can never switch a table on.
    """
    integrity = manifest.get("integrity") or {}
    return any(
        str(entry.get("name", "")).startswith(f"{kind}-shard-")
        for entry in integrity.get("files", [])
    )


def write_manifest(run_dir: Path, payload: Mapping[str, Any]) -> Path:
    return write_json(Path(run_dir) / MANIFEST_FILENAME, payload)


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


def _read_shard_manifests(decode_directory: Path) -> dict[int, dict[str, Any]]:
    """Load every shard manifest, keyed by a rank both sides agree on."""
    paths = sorted(Path(decode_directory).glob("manifest-shard-*.json"))
    if not paths:
        raise FileNotFoundError(
            f"No decode shard manifests under {decode_directory}"
        )
    shards: dict[int, dict[str, Any]] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{path} does not contain a manifest object")
        version = payload.get("artifact_schema_version")
        if version != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"{path.name} has artifact schema version {version!r}, expected "
                f"{ARTIFACT_SCHEMA_VERSION}; re-run the decode phase"
            )
        rank = int(path.name.removeprefix("manifest-shard-").removesuffix(".json"))
        declared = payload.get("shard_rank")
        if declared != rank:
            raise ValueError(
                f"{path.name} declares shard_rank {declared!r}; a shard's "
                "filename and payload must name the same rank"
            )
        shards[rank] = payload
    return shards


def _require_agreement(shards: Mapping[int, Mapping[str, Any]]) -> Mapping[str, Any]:
    reference = shards[min(shards)]
    for rank in sorted(shards):
        divergent = [
            key for key in INVARIANT_KEYS if shards[rank].get(key) != reference.get(key)
        ]
        if divergent:
            raise ValueError(
                f"decode shards disagree on {divergent}; re-run the decode phase"
            )
    return reference


def _require_rank_set(shards: Mapping[int, Any], shard_count: int) -> None:
    expected = set(range(shard_count))
    observed = set(shards)
    if observed != expected:
        missing = sorted(expected - observed)
        unexpected = sorted(observed - expected)
        raise ValueError(
            f"decode shards must cover ranks 0..{shard_count - 1}; missing "
            f"{missing}, unexpected {unexpected}"
        )


def _require_bounds(
    shards: Mapping[int, Mapping[str, Any]], total: int, shard_count: int
) -> None:
    for rank in sorted(shards):
        start, stop = shard_bounds(total, rank, shard_count)
        payload = shards[rank]
        observed = (int(payload["shard_start"]), int(payload["shard_stop"]))
        if observed != (start, stop):
            raise ValueError(
                f"shard {rank} covers rows {observed}, but a {shard_count}-way "
                f"split of {total} profiles puts it at {(start, stop)}"
            )
        if int(payload["profiles"]) != stop - start:
            raise ValueError(
                f"shard {rank} reports {payload['profiles']} profiles for rows "
                f"{start}..{stop}"
            )
    decoded = sum(int(shards[rank]["profiles"]) for rank in shards)
    if decoded != total:
        raise ValueError(
            f"decode shards cover {decoded} profiles, expected {total}"
        )


def _expected_shard_files(rank: int, payload: Mapping[str, Any]) -> set[str]:
    """Name exactly the files one rank must have published."""
    expected = {shard_name(KIND_ROUTES, rank)}
    if bool(payload.get("variational")):
        expected.add(shard_name(KIND_POSTERIOR, rank))
    retrieval = payload.get("retrieval") or {}
    if bool(retrieval.get("expected")):
        if rank != 0:
            raise ValueError(
                f"shard {rank} claims the retrieval probe, which only rank 0 runs"
            )
        expected.add(shard_name(KIND_RETRIEVAL, rank))
    return expected


def _reconcile_files(
    decode_directory: Path, shards: Mapping[int, Mapping[str, Any]]
) -> list[ArtifactDescriptor]:
    """Bind every declared file to the bytes actually on disk."""
    directory = Path(decode_directory)
    declared: dict[str, ArtifactDescriptor] = {}
    for rank in sorted(shards):
        payload = shards[rank]
        descriptors = [
            ArtifactDescriptor.from_dict(entry) for entry in payload.get("files", [])
        ]
        names = {descriptor.name for descriptor in descriptors}
        if len(names) != len(descriptors):
            raise ValueError(f"shard {rank} declares the same file twice")
        expected = _expected_shard_files(rank, payload)
        if names != expected:
            raise ValueError(
                f"shard {rank} declares {sorted(names)}, expected "
                f"{sorted(expected)}"
            )
        for descriptor in descriptors:
            if descriptor.name in declared:
                raise ValueError(
                    f"{descriptor.name} is declared by more than one shard"
                )
            declared[descriptor.name] = descriptor

    for name, descriptor in sorted(declared.items()):
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(
                f"{name} is declared by a shard manifest but missing from "
                f"{directory}"
            )
        observed_bytes = path.stat().st_size
        if observed_bytes != descriptor.bytes:
            raise ValueError(
                f"{name} holds {observed_bytes} bytes, the manifest declares "
                f"{descriptor.bytes}"
            )
        observed_digest = sha256_path(path)
        if observed_digest != descriptor.sha256:
            raise ValueError(
                f"{name} hashes to {observed_digest}, the manifest declares "
                f"{descriptor.sha256}"
            )
        observed_rows = shard_row_count(path)
        if observed_rows != descriptor.rows:
            raise ValueError(
                f"{name} holds {observed_rows} rows, the manifest declares "
                f"{descriptor.rows}"
            )

    permitted = set(declared) | {manifest_name(rank) for rank in shards}
    unexpected = sorted(
        child.name
        for child in directory.iterdir()
        if child.is_file() and child.name not in permitted
    )
    if unexpected:
        raise ValueError(
            f"{directory} holds files no shard manifest declares: {unexpected}. "
            "Remove them or decode into a fresh directory."
        )
    return [declared[name] for name in sorted(declared)]


def merge_shard_manifests(decode_directory: Path) -> dict[str, Any]:
    """Combine per-rank manifests into a fully reconciled run manifest.

    Every decode worker publishes ``manifest-shard-NNN.json`` last, after its
    own shards. The merge re-derives the run from those records and refuses
    anything it cannot account for, so a sharded array and a single-process run
    produce the same manifest — and a directory holding a stale shard, a missing
    rank, or a changed byte produces none.
    """
    decode_directory = Path(decode_directory)
    shards = _read_shard_manifests(decode_directory)
    reference = _require_agreement(shards)
    shard_count = int(reference["shard_count"])
    _require_rank_set(shards, shard_count)
    total = int(reference["total_profiles"])
    _require_bounds(shards, total, shard_count)
    files = _reconcile_files(decode_directory, shards)

    merged = {key: reference[key] for key in INVARIANT_KEYS if key in reference}
    merged["artifact_schema_version"] = ARTIFACT_SCHEMA_VERSION
    merged["profiles"] = total
    merged["shard_bounds"] = [
        list(shard_bounds(total, rank, shard_count)) for rank in sorted(shards)
    ]
    merged["retrieval"] = shards[0].get("retrieval")
    merged["retrieval_cohort_size"] = int(shards[0].get("retrieval_cohort_size", 0))
    merged["slurm_job_ids"] = [
        shards[rank].get("slurm_job_id")
        for rank in sorted(shards)
        if shards[rank].get("slurm_job_id")
    ]
    merged["decode_seconds"] = max(
        float(shards[rank]["decode_seconds"]) for rank in shards
    )
    merged["maximum_gpu_memory_mib"] = max(
        float(shards[rank].get("maximum_gpu_memory_mib") or 0.0) for rank in shards
    )
    merged["integrity"] = {
        "verified": True,
        "ranks": shard_count,
        "profiles": total,
        "files": [descriptor.as_dict() for descriptor in files],
    }
    return merged


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "DECODE_DIRNAME",
    "INSTRUCTIONS_FILENAME",
    "INVARIANT_KEYS",
    "KIND_POSTERIOR",
    "KIND_RETRIEVAL",
    "KIND_ROUTES",
    "MANIFEST_FILENAME",
    "METRICS_DIRNAME",
    "NO_DRAW",
    "ROUTE_DETERMINISTIC",
    "ROUTE_POSTERIOR_DRAW",
    "ROUTE_POSTERIOR_MEAN",
    "ROUTE_SHUFFLED_DETERMINISTIC",
    "ROUTE_SHUFFLED_POSTERIOR_MEAN",
    "SPEC_KEYS",
    "ArtifactDescriptor",
    "BundleTransaction",
    "ShardWriter",
    "copy_document",
    "decode_bundle",
    "decode_dir",
    "decode_root",
    "decode_spec_id",
    "git_commit",
    "manifest_has_kind",
    "manifest_name",
    "merge_shard_manifests",
    "posterior_schema",
    "read_manifest",
    "read_shards",
    "resolve_decode_dir",
    "retrieval_schema",
    "routes_schema",
    "shard_bounds",
    "shard_manifest_path",
    "shard_name",
    "shard_path",
    "write_csv",
    "write_json",
    "write_manifest",
]
