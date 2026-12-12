"""Aggregating span verdicts into per-dataset reports and a cross-dataset scorecard.

Everything here merges associatively, so a sharded run produces the same report as one process.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import DocumentFinding, SpanVerdict
from .taxonomy import CHECKABLE_KINDS, Kind
from .verdict import Status

MAX_EXAMPLES_PER_CHECK = 20
# Per-record attribute names make the unmapped set unbounded; keep a sample plus the true count.
MAX_UNMAPPED_LABELS = 200


@dataclass
class DatasetReport:
    """Counts and examples for one dataset, mergeable across shards."""

    dataset: str
    n_documents: int = 0
    n_spans: int = 0
    n_spans_by_kind: Counter = field(default_factory=Counter)
    status_counts: Counter = field(default_factory=Counter)
    status_counts_by_kind: dict[str, Counter] = field(default_factory=dict)
    check_failure_counts: Counter = field(default_factory=Counter)
    check_suspect_counts: Counter = field(default_factory=Counter)
    # Every check outcome keyed `kind:check:status`, which separates "passed" from "never ran".
    check_counts: Counter = field(default_factory=Counter)
    annotation_failure_counts: Counter = field(default_factory=Counter)
    region_source_counts: Counter = field(default_factory=Counter)
    finding_counts: Counter = field(default_factory=Counter)
    missing_annotation_counts_by_kind: Counter = field(default_factory=Counter)
    unmapped_labels: set = field(default_factory=set)
    examples: dict[str, list[dict]] = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    def update(self, verdicts: Sequence[SpanVerdict], findings: Sequence[DocumentFinding]) -> None:
        self.n_documents += 1
        for verdict in verdicts:
            self.n_spans += 1
            kind = str(verdict.kind)
            status = str(verdict.status)
            self.n_spans_by_kind[kind] += 1
            self.status_counts[status] += 1
            self.status_counts_by_kind.setdefault(kind, Counter())[status] += 1
            self.region_source_counts[verdict.region_source or "none"] += 1
            for check in verdict.value_verdict.checks:
                self.check_counts[f"{kind}:{check.name}:{check.status}"] += 1
            for name in verdict.value_verdict.failed_checks:
                self.check_failure_counts[f"{kind}:{name}"] += 1
                self._record_example(f"{kind}:{name}", verdict)
            for name in verdict.value_verdict.suspect_checks:
                self.check_suspect_counts[f"{kind}:{name}"] += 1
            for check in verdict.annotation_checks:
                if check.status is Status.INVALID:
                    self.annotation_failure_counts[f"{kind}:{check.name}"] += 1
                    self._record_example(f"annotation:{kind}:{check.name}", verdict)
        for finding in findings:
            self.finding_counts[finding.finding] += 1
            if finding.finding == "missing_annotation":
                self.missing_annotation_counts_by_kind[str(finding.evidence.get("kind", ""))] += 1

    def _record_example(self, key: str, verdict: SpanVerdict) -> None:
        bucket = self.examples.setdefault(key, [])
        if len(bucket) < MAX_EXAMPLES_PER_CHECK:
            bucket.append({"record_id": verdict.record_id, "label": verdict.label, "value": verdict.value[:120]})

    def merge(self, other: "DatasetReport") -> "DatasetReport":
        """Combine two shards' reports. Associative, so shard order cannot change the result."""
        merged = DatasetReport(dataset=self.dataset, config=self.config or other.config)
        merged.n_documents = self.n_documents + other.n_documents
        merged.n_spans = self.n_spans + other.n_spans
        for name in (
            "n_spans_by_kind",
            "status_counts",
            "check_failure_counts",
            "check_suspect_counts",
            "check_counts",
            "annotation_failure_counts",
            "region_source_counts",
            "finding_counts",
            "missing_annotation_counts_by_kind",
        ):
            setattr(merged, name, getattr(self, name) + getattr(other, name))
        for source in (self.status_counts_by_kind, other.status_counts_by_kind):
            for kind, counts in source.items():
                merged.status_counts_by_kind.setdefault(kind, Counter()).update(counts)
        combined = set(self.unmapped_labels) | set(other.unmapped_labels)
        merged.unmapped_labels = set(sorted(combined)[:MAX_UNMAPPED_LABELS])
        for source in (self.examples, other.examples):
            for key, values in source.items():
                bucket = merged.examples.setdefault(key, [])
                bucket.extend(values[: max(0, MAX_EXAMPLES_PER_CHECK - len(bucket))])
        return merged

    @property
    def checkable_coverage(self) -> float:
        """Share of spans whose kind can be mechanically verified at all."""
        if not self.n_spans:
            return 0.0
        checkable = sum(count for kind, count in self.n_spans_by_kind.items() if Kind(kind) in CHECKABLE_KINDS)
        return checkable / self.n_spans

    @property
    def invalid_rate(self) -> float:
        """Share of *verified* spans that failed. Unchecked spans are excluded, not counted clean."""
        verified = sum(
            self.status_counts.get(str(status), 0) for status in (Status.VALID, Status.SUSPECT, Status.INVALID)
        )
        return self.status_counts.get(str(Status.INVALID), 0) / verified if verified else 0.0

    @property
    def suspect_rate(self) -> float:
        """Share of verified spans that are SUSPECT; not to be summed with `invalid_rate`."""
        verified = sum(
            self.status_counts.get(str(status), 0) for status in (Status.VALID, Status.SUSPECT, Status.INVALID)
        )
        return self.status_counts.get(str(Status.SUSPECT), 0) / verified if verified else 0.0

    @property
    def defect_density(self) -> float:
        """INVALID spans over all spans: the only rate comparable across changes in coverage."""
        return self.status_counts.get(str(Status.INVALID), 0) / self.n_spans if self.n_spans else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "n_documents": self.n_documents,
            "n_spans": self.n_spans,
            "checkable_coverage": round(self.checkable_coverage, 4),
            "invalid_rate": round(self.invalid_rate, 4),
            "suspect_rate": round(self.suspect_rate, 4),
            "defect_density": round(self.defect_density, 4),
            "n_spans_by_kind": dict(self.n_spans_by_kind.most_common()),
            "status_counts": dict(self.status_counts),
            "status_counts_by_kind": {k: dict(v) for k, v in sorted(self.status_counts_by_kind.items())},
            "check_counts": dict(self.check_counts.most_common()),
            "check_failure_counts": dict(self.check_failure_counts.most_common()),
            "check_suspect_counts": dict(self.check_suspect_counts.most_common()),
            "annotation_failure_counts": dict(self.annotation_failure_counts.most_common()),
            "region_source_counts": dict(self.region_source_counts.most_common()),
            "finding_counts": dict(self.finding_counts.most_common()),
            "missing_annotation_counts_by_kind": dict(self.missing_annotation_counts_by_kind.most_common()),
            "n_unmapped_labels": len(self.unmapped_labels),
            "unmapped_labels": sorted(self.unmapped_labels)[:MAX_UNMAPPED_LABELS],
            "examples": self.examples,
            "config": self.config,
        }

    @classmethod
    def from_dict(cls, record: Mapping[str, object]) -> "DatasetReport":
        report = cls(dataset=str(record["dataset"]))
        report.n_documents = int(record.get("n_documents", 0))
        report.n_spans = int(record.get("n_spans", 0))
        report.n_spans_by_kind = Counter(record.get("n_spans_by_kind", {}))
        report.status_counts = Counter(record.get("status_counts", {}))
        report.status_counts_by_kind = {
            kind: Counter(counts) for kind, counts in dict(record.get("status_counts_by_kind", {})).items()
        }
        report.check_counts = Counter(record.get("check_counts", {}))
        report.check_failure_counts = Counter(record.get("check_failure_counts", {}))
        report.check_suspect_counts = Counter(record.get("check_suspect_counts", {}))
        report.annotation_failure_counts = Counter(record.get("annotation_failure_counts", {}))
        report.region_source_counts = Counter(record.get("region_source_counts", {}))
        report.finding_counts = Counter(record.get("finding_counts", {}))
        report.missing_annotation_counts_by_kind = Counter(record.get("missing_annotation_counts_by_kind", {}))
        report.unmapped_labels = set(record.get("unmapped_labels", ()))
        report.examples = dict(record.get("examples", {}))
        report.config = dict(record.get("config", {}))
        return report

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def merge_reports(reports: Iterable[DatasetReport]) -> DatasetReport:
    merged: DatasetReport | None = None
    for report in reports:
        merged = report if merged is None else merged.merge(report)
    if merged is None:
        raise ValueError("no reports to merge")
    return merged


def scorecard_rows(reports: Sequence[DatasetReport]) -> list[dict[str, object]]:
    """One row per (dataset, kind): the table that answers which source to train on."""
    rows: list[dict[str, object]] = []
    for report in reports:
        for kind, counts in sorted(report.status_counts_by_kind.items()):
            total = sum(counts.values())
            verified = sum(counts.get(str(s), 0) for s in (Status.VALID, Status.SUSPECT, Status.INVALID))
            rows.append(
                {
                    "dataset": report.dataset,
                    "kind": kind,
                    "n_spans": total,
                    "n_verified": verified,
                    "valid": counts.get(str(Status.VALID), 0),
                    "suspect": counts.get(str(Status.SUSPECT), 0),
                    "invalid": counts.get(str(Status.INVALID), 0),
                    "unchecked": counts.get(str(Status.UNCHECKED), 0),
                    "invalid_rate": round(counts.get(str(Status.INVALID), 0) / verified, 4) if verified else None,
                }
            )
    return rows


def write_scorecard(reports: Sequence[DatasetReport], out_dir: Path) -> None:
    """Write the cross-dataset scorecard as JSON and CSV."""
    import csv

    rows = scorecard_rows(reports)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scorecard.json").write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "dataset": r.dataset,
                        "n_documents": r.n_documents,
                        "n_spans": r.n_spans,
                        "checkable_coverage": round(r.checkable_coverage, 4),
                        "invalid_rate": round(r.invalid_rate, 4),
                        "suspect_rate": round(r.suspect_rate, 4),
                        "defect_density": round(r.defect_density, 4),
                        "unchecked_share": round(
                            r.status_counts.get(str(Status.UNCHECKED), 0) / r.n_spans if r.n_spans else 0.0, 4
                        ),
                        "region_sources": dict(r.region_source_counts.most_common(6)),
                    }
                    for r in reports
                ],
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if rows:
        with (out_dir / "scorecard.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
