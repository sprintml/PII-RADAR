"""On-disk contract for the ReGen copy/edit evaluation artifacts.

The GPU evaluation writes one Arrow row per (evaluated record, route) plus a
manifest; the CPU phase reads them and writes the CSV tables a report is
written from. Keeping both sides of the contract in one module means the
schema, the directory layout and the manifest keys cannot drift apart.

**One row per record, not per token.** Every figure the report quotes is a ratio
of sums of per-record counters, including the two that are not plain token sums:
``PIITypeMetrics.sample_count`` counts *records* containing a type, and
``story_exact_match`` is a per-record all-reduce. Per-record rows reproduce both
exactly at roughly 1/1000th of the volume of a per-token dump.

**The artifacts carry no text and no token ids** — only ``record_id`` and
integer counts. A per-token artifact useful for replacement metrics would have
to carry source, target and predicted token ids, which would make this
directory a reconstructable copy of the evaluated PII corpus. Report writers
therefore cannot quote example records from here, and must not imply they can.

Unlike the profile-reconstruction evaluation there is no shard plumbing:
``slurm/evaluate.sbatch`` runs one process per task, so the manifest is written
directly by the single writer. The shard *naming* is kept so that a future
sharded variant needs no reader change.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa

from ..artifact_io import (
    ShardWriter,
    git_commit,
    read_shard_batches,
    write_csv,
    write_json,
)

MANIFEST_FILENAME = "manifest.json"
RECORDS_DIRNAME = "records"
METRICS_DIRNAME = "metrics"
REPORT_DIRNAME = "report"
INSTRUCTIONS_FILENAME = "REPORT_INSTRUCTIONS.md"
ARTIFACT_SCHEMA_VERSION = 1

# Route names are part of the artifact contract: the CPU phase groups by them
# and the report instructions refer to them by name. ``shuffled`` exists only
# for a matched/shuffled conditioning run, and is a control, not a result.
ROUTE_MATCHED = "matched"
ROUTE_SHUFFLED = "shuffled"


def pii_type_struct() -> pa.DataType:
    """Per-PII-type counters for one record.

    A struct list rather than one column per type, because the label inventory
    is dataset-dependent (28 for AI4Privacy, 20 for Privasis, 7 for SPY) and the
    schema must not be.
    """
    return pa.struct(
        [
            pa.field("pii_type", pa.string(), nullable=False),
            pa.field("true_positives", pa.uint32(), nullable=False),
            pa.field("false_negatives", pa.uint32(), nullable=False),
            # Conditioned routes only.
            pa.field("replacement_correct", pa.uint32(), nullable=True),
            pa.field(
                "replacement_correct_on_predicted_edit", pa.uint32(), nullable=True
            ),
        ]
    )


def records_schema() -> pa.Schema:
    """One row per (evaluated record, route). Counters only.

    Quantities that are exactly derivable are deliberately absent, because every
    redundant column is a drift risk: ``edit_tokens`` is ``TP + FN``,
    ``copy_tokens`` is ``TN + FP``, ``story_token_count`` is ``valid_tokens``,
    per-type ``replacement_count`` is that type's ``TP + FN``, and
    ``replacement_correct_on_predicted_copy`` is ``replacement_correct`` minus
    ``replacement_correct_on_predicted_edit``.

    ``valid_tokens`` is kept despite equalling ``TP + TN + FP + FN``: it is the
    self-check that catches a mask bug, and it gives the report a mean record
    length, which the metrics JSON cannot currently state.
    """
    return pa.schema(
        [
            # Dataset order: the evaluation loader never shuffles.
            pa.field("global_row", pa.uint32(), nullable=False),
            pa.field("record_id", pa.string(), nullable=False),
            pa.field("route", pa.string(), nullable=False),
            pa.field("valid_tokens", pa.uint32(), nullable=False),
            pa.field("true_positives", pa.uint32(), nullable=False),
            pa.field("true_negatives", pa.uint32(), nullable=False),
            pa.field("false_positives", pa.uint32(), nullable=False),
            pa.field("false_negatives", pa.uint32(), nullable=False),
            # Conditioned evaluator only; null for the gate-only evaluator.
            pa.field("replacement_correct", pa.uint32(), nullable=True),
            pa.field(
                "replacement_correct_on_predicted_edit", pa.uint32(), nullable=True
            ),
            pa.field("story_correct", pa.uint32(), nullable=True),
            pa.field("story_exact_match", pa.bool_(), nullable=True),
            pa.field("pii_types", pa.list_(pii_type_struct()), nullable=False),
        ]
    )


# Directory names that identify a *snapshot within* a run rather than the run.
# Every recipe writes its final checkpoint to `<run>/model.pth`, so only the
# in-run snapshots need the run name prepended to stay distinguishable.
SNAPSHOT_DIRNAMES = ("best_validation",)
SNAPSHOT_DIRNAME_PREFIXES = ("checkpoint-",)


def _is_snapshot_dirname(name: str) -> bool:
    return name in SNAPSHOT_DIRNAMES or name.startswith(SNAPSHOT_DIRNAME_PREFIXES)


def run_name(model_name: str, checkpoint_path: str | None) -> str:
    """Name the directory for one checkpoint's evaluations.

    Two runs' ``best_validation/model.pth`` would otherwise both be named
    ``best_validation`` and write into one directory, so a snapshot directory
    is qualified by the run it belongs to.
    """
    if not checkpoint_path:
        return model_name
    checkpoint = Path(checkpoint_path)
    name = checkpoint.parent.name
    if not name:
        return checkpoint.stem
    if _is_snapshot_dirname(name):
        parent = checkpoint.parent.parent.name
        return f"{parent}__{name}" if parent else name
    return name


def evaluation_name(dataset_task: str) -> str:
    """Name one evaluation within a run."""
    if not dataset_task:
        raise ValueError("an evaluation is named by its dataset task")
    return dataset_task


def artifact_run_directory(
    artifact_dir: str | Path,
    model_name: str,
    checkpoint_path: str | None,
    dataset_task: str,
) -> Path:
    """Locate one evaluation's artifact directory.

    A pure function of arguments the caller already holds, so the artifact
    directory and the metrics-JSON path in
    :func:`~src.edit_regen.evaluation.regen.reporting._output_path` cannot
    diverge.
    """
    return (
        Path(artifact_dir)
        / run_name(model_name, checkpoint_path)
        / evaluation_name(dataset_task)
    )


def records_path(run_dir: Path, rank: int = 0) -> Path:
    return Path(run_dir) / RECORDS_DIRNAME / f"records-shard-{int(rank):03d}.arrow"


def read_records(run_dir: Path) -> Iterator[pa.RecordBatch]:
    """Yield every per-record batch in shard order."""
    directory = Path(run_dir) / RECORDS_DIRNAME
    try:
        yield from read_shard_batches(directory, "records-shard-*.arrow")
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"No record shards under {directory}. Run the GPU evaluation first."
        ) from error


def has_records(run_dir: Path) -> bool:
    directory = Path(run_dir) / RECORDS_DIRNAME
    return any(directory.glob("records-shard-*.arrow"))


def write_manifest(run_dir: Path, payload: Mapping[str, Any]) -> Path:
    return write_json(Path(run_dir) / MANIFEST_FILENAME, payload)


def read_manifest(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / MANIFEST_FILENAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"No {MANIFEST_FILENAME} in {run_dir}. Run the GPU evaluation first."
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


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "INSTRUCTIONS_FILENAME",
    "MANIFEST_FILENAME",
    "METRICS_DIRNAME",
    "RECORDS_DIRNAME",
    "REPORT_DIRNAME",
    "ROUTE_MATCHED",
    "ROUTE_SHUFFLED",
    "ShardWriter",
    "artifact_run_directory",
    "evaluation_name",
    "git_commit",
    "has_records",
    "pii_type_struct",
    "read_manifest",
    "read_records",
    "records_path",
    "records_schema",
    "SNAPSHOT_DIRNAMES",
    "run_name",
    "write_csv",
    "write_json",
    "write_manifest",
]
