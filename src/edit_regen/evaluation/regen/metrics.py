"""CPU phase: derive the report's CSV tables from the per-record artifacts.

No GPU, no model, no Hydra. Every number is an integer sum over the Arrow rows
followed by one division, so this phase is re-runnable and cheap enough to run
inline at the end of the GPU job.

The column tuples below *are* the report contract: a report quotes these
columns, and nothing else is measured.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import (
    INSTRUCTIONS_FILENAME,
    METRICS_DIRNAME,
    ROUTE_MATCHED,
    ROUTE_SHUFFLED,
    read_manifest,
    read_records,
    write_csv,
    write_json,
)

GATE_SUMMARY_COLUMNS = (
    "route",
    "records",
    "valid_tokens",
    "mean_valid_tokens",
    "edit_tokens",
    "copy_tokens",
    "true_positives",
    "true_negatives",
    "false_positives",
    "false_negatives",
    "tpr",
    "tnr",
    "fpr",
    "fnr",
    "precision",
)

PII_TYPE_COLUMNS = (
    "route",
    "pii_type",
    "records",
    "edit_tokens",
    "true_positives",
    "false_negatives",
    "tpr",
    "fnr",
    "replacement_count",
    "replacement_correct",
    "replacement_accuracy",
    "replacement_correct_on_predicted_edit",
    "attempted_replacement_accuracy",
)

REPLACEMENT_COLUMNS = (
    "route",
    "edit_tokens",
    "replacement_count",
    "replacement_correct",
    "replacement_accuracy",
    "replacement_correct_on_predicted_copy",
    "copied_contribution",
    "replacement_correct_on_predicted_edit",
    "attempted_replacement_accuracy",
    "story_correct",
    "story_token_count",
    "story_token_accuracy",
    "story_exact_match",
    "story_exact_match_rate",
)

PER_RECORD_COLUMNS = (
    "global_row",
    "record_id",
    "route",
    "valid_tokens",
    "true_positives",
    "true_negatives",
    "false_positives",
    "false_negatives",
    "tpr",
    "tnr",
    "precision",
    "replacement_correct",
    "replacement_accuracy",
    "story_correct",
    "story_token_accuracy",
    "story_exact_match",
)

CHECK_COLUMNS = ("route", "check", "value", "expected", "passed")

ROUTE_DELTA_COLUMNS = ("metric", "matched", "shuffled", "delta")

_DELTA_METRICS = (
    "tpr",
    "tnr",
    "precision",
    "replacement_accuracy",
    "attempted_replacement_accuracy",
    "story_token_accuracy",
    "story_exact_match_rate",
)


def _rate(numerator: int | None, denominator: int | None) -> float | None:
    """Match ``CopyEditMetrics._rate``: undefined rather than zero at 0/0.

    A ``None`` reaches the CSV as an empty cell, mirroring the metrics JSON's
    ``null``. An empty cell means undefined, never zero.
    """
    if numerator is None or not denominator:
        return None
    return numerator / denominator


class _RouteState:
    """Running totals for one route."""

    def __init__(self, route: str) -> None:
        self.route = str(route)
        self.records = 0
        self.conditioned = False
        self.counters: dict[str, int] = dict.fromkeys(
            (
                "valid_tokens",
                "true_positives",
                "true_negatives",
                "false_positives",
                "false_negatives",
                "replacement_correct",
                "replacement_correct_on_predicted_edit",
                "story_correct",
                "story_exact_match",
            ),
            0,
        )
        self.types: dict[str, dict[str, int]] = {}

    def update(self, row: Mapping[str, Any]) -> None:
        self.records += 1
        if row.get("replacement_correct") is not None:
            self.conditioned = True
        for key in self.counters:
            if key == "story_exact_match":
                self.counters[key] += 1 if row.get("story_exact_match") else 0
                continue
            value = row.get(key)
            if value is not None:
                self.counters[key] += int(value)
        for entry in row["pii_types"] or ():
            bucket = self.types.setdefault(
                str(entry["pii_type"]),
                dict.fromkeys(
                    (
                        "records",
                        "true_positives",
                        "false_negatives",
                        "replacement_correct",
                        "replacement_correct_on_predicted_edit",
                    ),
                    0,
                ),
            )
            bucket["records"] += 1
            bucket["true_positives"] += int(entry["true_positives"])
            bucket["false_negatives"] += int(entry["false_negatives"])
            for key in (
                "replacement_correct",
                "replacement_correct_on_predicted_edit",
            ):
                value = entry.get(key)
                if value is not None:
                    bucket[key] += int(value)

    @property
    def edit_tokens(self) -> int:
        return self.counters["true_positives"] + self.counters["false_negatives"]

    @property
    def copy_tokens(self) -> int:
        return self.counters["true_negatives"] + self.counters["false_positives"]

    def gate_row(self) -> dict[str, Any]:
        counters = self.counters
        predicted_edits = counters["true_positives"] + counters["false_positives"]
        return {
            "route": self.route,
            "records": self.records,
            "valid_tokens": counters["valid_tokens"],
            "mean_valid_tokens": _rate(counters["valid_tokens"], self.records),
            "edit_tokens": self.edit_tokens,
            "copy_tokens": self.copy_tokens,
            "true_positives": counters["true_positives"],
            "true_negatives": counters["true_negatives"],
            "false_positives": counters["false_positives"],
            "false_negatives": counters["false_negatives"],
            "tpr": _rate(counters["true_positives"], self.edit_tokens),
            "tnr": _rate(counters["true_negatives"], self.copy_tokens),
            "fpr": _rate(counters["false_positives"], self.copy_tokens),
            "fnr": _rate(counters["false_negatives"], self.edit_tokens),
            "precision": _rate(counters["true_positives"], predicted_edits),
        }

    def replacement_row(self) -> dict[str, Any]:
        counters = self.counters
        attempted = counters["replacement_correct_on_predicted_edit"]
        copied = counters["replacement_correct"] - attempted
        return {
            "route": self.route,
            "edit_tokens": self.edit_tokens,
            "replacement_count": self.edit_tokens,
            "replacement_correct": counters["replacement_correct"],
            "replacement_accuracy": _rate(
                counters["replacement_correct"], self.edit_tokens
            ),
            "replacement_correct_on_predicted_copy": copied,
            "copied_contribution": _rate(copied, self.edit_tokens),
            "replacement_correct_on_predicted_edit": attempted,
            "attempted_replacement_accuracy": _rate(
                attempted, counters["true_positives"]
            ),
            "story_correct": counters["story_correct"],
            "story_token_count": counters["valid_tokens"],
            "story_token_accuracy": _rate(
                counters["story_correct"], counters["valid_tokens"]
            ),
            "story_exact_match": counters["story_exact_match"],
            "story_exact_match_rate": _rate(
                counters["story_exact_match"], self.records
            ),
        }

    def type_rows(self) -> list[dict[str, Any]]:
        rows = []
        for pii_type in sorted(self.types):
            bucket = self.types[pii_type]
            edit_tokens = bucket["true_positives"] + bucket["false_negatives"]
            attempted = bucket["replacement_correct_on_predicted_edit"]
            rows.append(
                {
                    "route": self.route,
                    "pii_type": pii_type,
                    "records": bucket["records"],
                    "edit_tokens": edit_tokens,
                    "true_positives": bucket["true_positives"],
                    "false_negatives": bucket["false_negatives"],
                    "tpr": _rate(bucket["true_positives"], edit_tokens),
                    "fnr": _rate(bucket["false_negatives"], edit_tokens),
                    "replacement_count": edit_tokens if self.conditioned else None,
                    "replacement_correct": (
                        bucket["replacement_correct"] if self.conditioned else None
                    ),
                    "replacement_accuracy": (
                        _rate(bucket["replacement_correct"], edit_tokens)
                        if self.conditioned
                        else None
                    ),
                    "replacement_correct_on_predicted_edit": (
                        attempted if self.conditioned else None
                    ),
                    "attempted_replacement_accuracy": (
                        _rate(attempted, bucket["true_positives"])
                        if self.conditioned
                        else None
                    ),
                }
            )
        return rows


def _per_record_row(row: Mapping[str, Any]) -> dict[str, Any]:
    edit_tokens = int(row["true_positives"]) + int(row["false_negatives"])
    copy_tokens = int(row["true_negatives"]) + int(row["false_positives"])
    predicted_edits = int(row["true_positives"]) + int(row["false_positives"])
    return {
        "global_row": int(row["global_row"]),
        "record_id": row["record_id"],
        "route": row["route"],
        "valid_tokens": int(row["valid_tokens"]),
        "true_positives": int(row["true_positives"]),
        "true_negatives": int(row["true_negatives"]),
        "false_positives": int(row["false_positives"]),
        "false_negatives": int(row["false_negatives"]),
        "tpr": _rate(int(row["true_positives"]), edit_tokens),
        "tnr": _rate(int(row["true_negatives"]), copy_tokens),
        "precision": _rate(int(row["true_positives"]), predicted_edits),
        "replacement_correct": row.get("replacement_correct"),
        "replacement_accuracy": _rate(row.get("replacement_correct"), edit_tokens),
        "story_correct": row.get("story_correct"),
        "story_token_accuracy": _rate(
            row.get("story_correct"), int(row["valid_tokens"])
        ),
        "story_exact_match": row.get("story_exact_match"),
    }


def _checks(
    states: Mapping[str, _RouteState],
    manifest: Mapping[str, Any],
    metrics_json: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for route, state in states.items():
        counters = state.counters
        summed = (
            counters["true_positives"]
            + counters["true_negatives"]
            + counters["false_positives"]
            + counters["false_negatives"]
        )
        rows.append(
            {
                "route": route,
                "check": "counters_sum_to_valid_tokens",
                "value": summed,
                "expected": counters["valid_tokens"],
                "passed": summed == counters["valid_tokens"],
            }
        )
        expected_records = manifest.get("records")
        rows.append(
            {
                "route": route,
                "check": "records_match_manifest",
                "value": state.records,
                "expected": expected_records,
                "passed": expected_records is None
                or int(expected_records) == state.records,
            }
        )
        type_edit_tokens = sum(
            bucket["true_positives"] + bucket["false_negatives"]
            for bucket in state.types.values()
        )
        # Annotation types need not be disjoint: Privasis's literal matching can
        # assign one span to two attributes. The sum can therefore exceed the
        # gate's edit tokens, and that is informational, not a failure.
        rows.append(
            {
                "route": route,
                "check": "type_edit_tokens_versus_gate_edit_tokens",
                "value": type_edit_tokens,
                "expected": state.edit_tokens,
                "passed": type_edit_tokens >= state.edit_tokens,
            }
        )
        if metrics_json is not None and route == ROUTE_MATCHED:
            reference = metrics_json.get("metrics", {})
            for key in (
                "true_positives",
                "true_negatives",
                "false_positives",
                "false_negatives",
            ):
                expected = reference.get(key)
                rows.append(
                    {
                        "route": route,
                        "check": f"metrics_json_{key}",
                        "value": counters[key],
                        "expected": expected,
                        "passed": expected is None or int(expected) == counters[key],
                    }
                )
    return rows


def _route_delta_rows(
    gate_rows: Sequence[Mapping[str, Any]],
    replacement_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    combined: dict[str, dict[str, Any]] = {}
    for row in list(gate_rows) + list(replacement_rows):
        combined.setdefault(str(row["route"]), {}).update(row)
    matched = combined.get(ROUTE_MATCHED)
    shuffled = combined.get(ROUTE_SHUFFLED)
    if matched is None or shuffled is None:
        return []
    rows = []
    for metric in _DELTA_METRICS:
        left = matched.get(metric)
        right = shuffled.get(metric)
        if left is None and right is None:
            continue
        rows.append(
            {
                "metric": metric,
                "matched": left,
                "shuffled": right,
                "delta": (
                    left - right if left is not None and right is not None else None
                ),
            }
        )
    return rows


def compute_metrics(
    run_dir: str | Path,
    *,
    metrics_json_path: str | Path | None = None,
) -> Path:
    """Write every CSV table for one evaluation, then install the instructions."""
    run_dir = Path(run_dir)
    manifest = read_manifest(run_dir)

    states: dict[str, _RouteState] = {}
    per_record: list[dict[str, Any]] = []
    for batch in read_records(run_dir):
        for row in batch.to_pylist():
            route = str(row["route"])
            state = states.get(route)
            if state is None:
                state = states[route] = _RouteState(route)
            state.update(row)
            per_record.append(_per_record_row(row))
    if not states:
        raise ValueError(f"No per-record rows under {run_dir}")

    reference = None
    resolved_json = metrics_json_path or manifest.get("metrics_json_path")
    if resolved_json is not None:
        try:
            reference = json.loads(Path(resolved_json).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            reference = None

    ordered = sorted(states, key=lambda route: (route != ROUTE_MATCHED, route))
    gate_rows = [states[route].gate_row() for route in ordered]
    type_rows = [row for route in ordered for row in states[route].type_rows()]
    replacement_rows = [
        states[route].replacement_row()
        for route in ordered
        if states[route].conditioned
    ]
    check_rows = _checks(
        {route: states[route] for route in ordered}, manifest, reference
    )
    per_record.sort(key=lambda row: (row["route"] != ROUTE_MATCHED, row["global_row"]))

    metrics_dir = run_dir / METRICS_DIRNAME
    tables = {
        "gate_summary": (GATE_SUMMARY_COLUMNS, gate_rows),
        "pii_type_recall": (PII_TYPE_COLUMNS, type_rows),
        "per_record": (PER_RECORD_COLUMNS, per_record),
        "checks": (CHECK_COLUMNS, check_rows),
    }
    if replacement_rows:
        tables["replacement"] = (REPLACEMENT_COLUMNS, replacement_rows)
    delta_rows = _route_delta_rows(gate_rows, replacement_rows)
    if delta_rows:
        tables["route_delta"] = (ROUTE_DELTA_COLUMNS, delta_rows)
    for name, (columns, rows) in tables.items():
        write_csv(metrics_dir / f"{name}.csv", columns, rows)

    payload = dict(manifest)
    payload["metrics"] = {
        "routes": ordered,
        "records_per_route": {route: states[route].records for route in ordered},
        "tables": sorted(tables),
        "checks_passed": all(bool(row["passed"]) for row in check_rows),
    }
    if metrics_json_path is not None:
        payload["metrics_json_path"] = str(metrics_json_path)
    write_json(run_dir / "manifest.json", payload)
    _install_instructions(run_dir)
    print(
        f"Wrote {len(tables)} metric tables for {len(per_record)} record rows "
        f"to {metrics_dir}"
    )
    return metrics_dir


def _install_instructions(run_dir: Path) -> Path:
    """Copy the report instructions beside the CSVs."""
    source = Path(__file__).with_name(INSTRUCTIONS_FILENAME)
    destination = Path(run_dir) / INSTRUCTIONS_FILENAME
    shutil.copyfile(source, destination)
    return destination


__all__ = [
    "CHECK_COLUMNS",
    "GATE_SUMMARY_COLUMNS",
    "PER_RECORD_COLUMNS",
    "PII_TYPE_COLUMNS",
    "REPLACEMENT_COLUMNS",
    "ROUTE_DELTA_COLUMNS",
    "compute_metrics",
]
