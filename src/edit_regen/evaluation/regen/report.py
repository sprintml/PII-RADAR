"""Cross-task roll-up: one bundle per checkpoint, covering every task.

The headline tables of a ReGen report are cross-dataset — the reference report
puts synthetic, five Privasis partitions and AI4Privacy in one table — so
per-task directories alone do not yet replace log scraping. This module reads
every task's CSVs under an artifacts root, groups them by checkpoint run, and
writes one bundle a report can be written from end to end.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import (
    INSTRUCTIONS_FILENAME,
    METRICS_DIRNAME,
    REPORT_DIRNAME,
    read_manifest,
    write_csv,
    write_json,
)

DATASET_SUMMARY_COLUMNS = (
    "task",
    "evaluator",
    "route",
    "same_value_targets",
    "records",
    "skipped_records",
    "source_records",
    "valid_tokens",
    "mean_valid_tokens",
    "edit_tokens",
    "true_positives",
    "true_negatives",
    "false_positives",
    "false_negatives",
    "tpr",
    "tnr",
    "fpr",
    "fnr",
    "precision",
    "replacement_accuracy",
    "attempted_replacement_accuracy",
    "copied_contribution",
    "story_token_accuracy",
    "story_exact_match_rate",
)

PII_TYPE_RECALL_COLUMNS = (
    "task",
    "route",
    "pii_type",
    "records",
    "edit_tokens",
    "true_positives",
    "false_negatives",
    "tpr",
    "attempted_replacement_accuracy",
)

PROVENANCE_COLUMNS = (
    "task",
    "dataset_name",
    "revision",
    "subset",
    "split",
    "data_files",
    "sample_count",
    "skipped_record_count",
    "source_record_count",
    "seed",
    "copy_threshold",
    "checkpoint_sha256",
)

# A roll-up is only meaningful across tasks that share these.
_INVARIANT_KEYS = ("checkpoint_path", "checkpoint_sha256")
_INVARIANT_EVALUATION_KEYS = ("seed", "copy_threshold")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _task_directories(root: Path) -> list[Path]:
    return sorted(
        path.parent
        for path in Path(root).glob("*/*/manifest.json")
        if (path.parent / METRICS_DIRNAME).is_dir()
    )


def _merge(rows: Iterable[Mapping[str, str]]) -> dict[str, dict[str, str]]:
    merged: dict[str, dict[str, str]] = {}
    for row in rows:
        merged.setdefault(str(row["route"]), {}).update(row)
    return merged


def _check_invariants(manifests: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
    head_task, head = manifests[0]
    for task, manifest in manifests[1:]:
        divergent = [key for key in _INVARIANT_KEYS if manifest.get(key) != head.get(key)]
        divergent += [
            key
            for key in _INVARIANT_EVALUATION_KEYS
            if manifest.get("evaluation", {}).get(key)
            != head.get("evaluation", {}).get(key)
        ]
        if divergent:
            raise ValueError(
                f"Tasks {head_task!r} and {task!r} disagree on {divergent}; "
                "roll up only evaluations of the same checkpoint and protocol"
            )


def build_report_bundle(root: str | Path) -> list[Path]:
    """Write one report bundle per checkpoint run under ``root``."""
    root = Path(root)
    by_run: dict[Path, list[Path]] = {}
    for task_dir in _task_directories(root):
        by_run.setdefault(task_dir.parent, []).append(task_dir)
    if not by_run:
        raise FileNotFoundError(f"No task artifact directories under {root}")

    bundles: list[Path] = []
    for run_dir, task_dirs in sorted(by_run.items()):
        manifests = [(path.name, read_manifest(path)) for path in task_dirs]
        _check_invariants(manifests)

        summary_rows: list[dict[str, Any]] = []
        type_rows: list[dict[str, Any]] = []
        provenance_rows: list[dict[str, Any]] = []
        for task_dir, (task, manifest) in zip(task_dirs, manifests):
            metrics_dir = task_dir / METRICS_DIRNAME
            dataset = manifest.get("dataset", {})
            evaluation = manifest.get("evaluation", {})
            gate = _merge(_read_csv(metrics_dir / "gate_summary.csv"))
            replacement = _merge(_read_csv(metrics_dir / "replacement.csv"))
            for route in sorted(gate):
                row = {"task": task, "route": route}
                row.update(
                    {
                        "evaluator": manifest.get("evaluator"),
                        "same_value_targets": manifest.get("same_value_targets"),
                        "skipped_records": dataset.get("skipped_record_count"),
                        "source_records": dataset.get("source_record_count"),
                    }
                )
                for source in (gate[route], replacement.get(route, {})):
                    row.update(
                        {
                            key: value
                            for key, value in source.items()
                            if key in DATASET_SUMMARY_COLUMNS
                            and key not in ("task", "route")
                        }
                    )
                summary_rows.append(row)
            for entry in _read_csv(metrics_dir / "pii_type_recall.csv"):
                type_rows.append(
                    {
                        "task": task,
                        **{
                            key: entry.get(key)
                            for key in PII_TYPE_RECALL_COLUMNS
                            if key != "task"
                        },
                    }
                )
            data_files = dataset.get("data_files") or []
            provenance_rows.append(
                {
                    "task": task,
                    "dataset_name": dataset.get("dataset_name"),
                    "revision": dataset.get("revision"),
                    "subset": dataset.get("subset"),
                    "split": dataset.get("split"),
                    "data_files": ";".join(str(path) for path in data_files),
                    "sample_count": dataset.get("sample_count"),
                    "skipped_record_count": dataset.get("skipped_record_count"),
                    "source_record_count": dataset.get("source_record_count"),
                    "seed": evaluation.get("seed"),
                    "copy_threshold": evaluation.get("copy_threshold"),
                    "checkpoint_sha256": manifest.get("checkpoint_sha256"),
                }
            )

        bundle = run_dir / REPORT_DIRNAME
        write_csv(bundle / "dataset_summary.csv", DATASET_SUMMARY_COLUMNS, summary_rows)
        write_csv(bundle / "pii_type_recall.csv", PII_TYPE_RECALL_COLUMNS, type_rows)
        write_csv(bundle / "provenance.csv", PROVENANCE_COLUMNS, provenance_rows)
        head = manifests[0][1]
        write_json(
            bundle / "manifest.json",
            {
                "artifact_schema_version": head.get("artifact_schema_version"),
                "checkpoint_path": head.get("checkpoint_path"),
                "checkpoint_sha256": head.get("checkpoint_sha256"),
                "base_model": head.get("base_model"),
                "architecture": head.get("architecture"),
                "experiment_name": head.get("experiment_name"),
                "git_commit": head.get("git_commit"),
                "tasks": [task for task, _ in manifests],
                "evaluation": head.get("evaluation", {}),
            },
        )
        instructions = Path(__file__).with_name(INSTRUCTIONS_FILENAME)
        (bundle / INSTRUCTIONS_FILENAME).write_bytes(instructions.read_bytes())
        print(
            f"Wrote a {len(manifests)}-task report bundle to {bundle}"
        )
        bundles.append(bundle)
    return bundles


__all__ = [
    "DATASET_SUMMARY_COLUMNS",
    "PII_TYPE_RECALL_COLUMNS",
    "PROVENANCE_COLUMNS",
    "build_report_bundle",
]
