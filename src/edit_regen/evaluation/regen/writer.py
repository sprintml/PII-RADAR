"""Buffered per-record artifact writer with an in-process reconciliation gate.

The writer accumulates its own totals while streaming rows to disk, and
:meth:`RecordWriter.reconcile` compares them against the metric containers'
totals before the shard is promoted. The artifact and the metrics JSON come from
the same batch loop, so a disagreement means the per-record reduction in
:mod:`.records` has drifted from ``update()`` — and in that case no artifact is
written at all, while the JSON still is. Degradation is safe in that direction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .accumulators import CopyEditMetrics, ProfileConditionedMetrics
from .artifacts import ShardWriter, records_path, records_schema

_BUFFER_ROWS = 2048


class RecordWriter:
    """Stream per-record rows into one Arrow shard, tracking running totals."""

    def __init__(self, run_dir: Path, *, rank: int = 0) -> None:
        self._schema = records_schema()
        self._writer = ShardWriter(records_path(run_dir, rank), self._schema)
        self._buffer: list[Mapping[str, Any]] = []
        self.rows_by_route: dict[str, int] = {}
        self.totals: dict[str, dict[str, int]] = {}
        self.type_totals: dict[str, dict[str, dict[str, int]]] = {}

    def sink(self, route: str):
        """Return a callable that records rows for one route."""

        def _sink(rows: Sequence[Mapping[str, Any]]) -> None:
            self.write(route, rows)

        return _sink

    def write(self, route: str, rows: Sequence[Mapping[str, Any]]) -> None:
        totals = self.totals.setdefault(route, {})
        type_totals = self.type_totals.setdefault(route, {})
        for row in rows:
            self.rows_by_route[route] = self.rows_by_route.get(route, 0) + 1
            for key in (
                "valid_tokens",
                "true_positives",
                "true_negatives",
                "false_positives",
                "false_negatives",
                "replacement_correct",
                "replacement_correct_on_predicted_edit",
                "story_correct",
            ):
                value = row.get(key)
                if value is not None:
                    totals[key] = totals.get(key, 0) + int(value)
            if row.get("story_exact_match"):
                totals["story_exact_match"] = totals.get("story_exact_match", 0) + 1
            for entry in row["pii_types"]:
                bucket = type_totals.setdefault(
                    str(entry["pii_type"]),
                    {
                        "true_positives": 0,
                        "false_negatives": 0,
                        "sample_count": 0,
                        "replacement_correct": 0,
                        "replacement_correct_on_predicted_edit": 0,
                    },
                )
                bucket["true_positives"] += int(entry["true_positives"])
                bucket["false_negatives"] += int(entry["false_negatives"])
                bucket["sample_count"] += 1
                for key in (
                    "replacement_correct",
                    "replacement_correct_on_predicted_edit",
                ):
                    value = entry.get(key)
                    if value is not None:
                        bucket[key] += int(value)
        self._buffer.extend(rows)
        if len(self._buffer) >= _BUFFER_ROWS:
            self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            return
        self._writer.write(
            {
                name: [row[name] for row in self._buffer]
                for name in self._schema.names
            }
        )
        self._buffer = []

    def reconcile(
        self,
        route: str,
        metrics: CopyEditMetrics | ProfileConditionedMetrics,
    ) -> None:
        """Fail loudly when the artifact totals disagree with the JSON totals."""
        gate = metrics.gate if isinstance(metrics, ProfileConditionedMetrics) else metrics
        totals = self.totals.get(route, {})
        expected: dict[str, int] = {
            "true_positives": gate.true_positives,
            "true_negatives": gate.true_negatives,
            "false_positives": gate.false_positives,
            "false_negatives": gate.false_negatives,
        }
        if isinstance(metrics, ProfileConditionedMetrics):
            expected.update(
                {
                    "replacement_correct": metrics.replacement_correct,
                    "story_correct": metrics.story_correct,
                    "story_exact_match": metrics.story_exact_match,
                    "valid_tokens": metrics.story_token_count,
                }
            )
        divergent = [
            f"{key}: artifact {totals.get(key, 0)} != metrics {value}"
            for key, value in expected.items()
            if totals.get(key, 0) != int(value)
        ]
        if self.rows_by_route.get(route, 0) != int(gate.sample_count):
            divergent.append(
                f"records: artifact {self.rows_by_route.get(route, 0)} != "
                f"metrics {gate.sample_count}"
            )
        observed_types = self.type_totals.get(route, {})
        for pii_type, type_metrics in gate.pii_type_metrics.items():
            bucket = observed_types.get(str(pii_type))
            if bucket is None:
                divergent.append(f"pii_type {pii_type!r} missing from the artifact")
                continue
            for key, value in (
                ("true_positives", type_metrics.true_positives),
                ("false_negatives", type_metrics.false_negatives),
                ("sample_count", type_metrics.sample_count),
            ):
                if bucket[key] != int(value):
                    divergent.append(
                        f"pii_type {pii_type!r} {key}: artifact {bucket[key]} "
                        f"!= metrics {value}"
                    )
        if divergent:
            raise RuntimeError(
                "Per-record artifact totals disagree with the evaluation metrics "
                "for route " + repr(route) + ": " + "; ".join(divergent)
            )

    def close(self) -> None:
        self._flush()
        self._writer.close()

    def discard(self) -> None:
        self._buffer = []
        self._writer.discard()


__all__ = ["RecordWriter"]
