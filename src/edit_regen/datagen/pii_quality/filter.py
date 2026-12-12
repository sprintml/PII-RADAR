"""Writing filtered copies of a dataset, with invalid spans retired.

Only INVALID retires a span by default. Document text is never modified: for the built corpora a
retired span moves into `ignore_spans` rather than vanishing, so it is never scored as a missed
detection.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .datasets import DROP_SPAN, MOVE_TO_IGNORE
from .verdict import Status

QUALITY_REASON = "quality"


@dataclass(frozen=True)
class FilterPolicy:
    """Which verdicts retire a span."""

    drop_statuses: frozenset = frozenset({Status.INVALID})

    def retires(self, status: str) -> bool:
        return status in {str(s) for s in self.drop_statuses}


@dataclass
class FilterReport:
    """What the filtering pass actually changed."""

    dataset: str
    policy: str
    n_documents: int = 0
    n_spans_in: int = 0
    n_spans_retired: int = 0
    retired_by_label: Counter = field(default_factory=Counter)
    retired_by_check: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "policy": self.policy,
            "n_documents": self.n_documents,
            "n_spans_in": self.n_spans_in,
            "n_spans_retired": self.n_spans_retired,
            "retired_share": round(self.n_spans_retired / self.n_spans_in, 4) if self.n_spans_in else 0.0,
            "retired_by_label": dict(self.retired_by_label.most_common()),
            "retired_by_check": dict(self.retired_by_check.most_common()),
        }


def load_retired_spans(verdict_paths: Iterable[Path], policy: FilterPolicy) -> dict[str, dict[int, list[str]]]:
    """Map record_id -> span_index -> failed check names, for every span the policy retires."""
    retired: dict[str, dict[int, list[str]]] = {}
    for path in verdict_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if not policy.retires(str(record.get("status"))):
                    continue
                failed = [
                    check["name"]
                    for check in (*record.get("checks", ()), *record.get("annotation_checks", ()))
                    if check.get("status") == str(Status.INVALID)
                ]
                retired.setdefault(str(record["record_id"]), {})[int(record["span_index"])] = failed
    return retired


def filter_corpus_documents(
    documents_path: Path,
    out_path: Path,
    retired: Mapping[str, Mapping[int, list[str]]],
    *,
    dataset: str,
    move_to_ignore: bool,
) -> FilterReport:
    """Rewrite `documents.jsonl` with retired gold spans moved to `ignore_spans` (or dropped).

    Span indices follow the adapter's ordering: gold spans first, then ignore spans.
    """
    report = FilterReport(dataset=dataset, policy=MOVE_TO_IGNORE if move_to_ignore else DROP_SPAN)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with documents_path.open(encoding="utf-8") as source, out_path.open("w", encoding="utf-8") as sink:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            report.n_documents += 1
            gold = list(record.get("spans", ()))
            ignored = list(record.get("ignore_spans", ()))
            report.n_spans_in += len(gold) + len(ignored)

            retired_here = retired.get(str(record["sample_id"]), {})
            kept_gold, moved = [], []
            for index, span in enumerate(gold):
                failed = retired_here.get(index)
                if failed is None:
                    kept_gold.append(span)
                    continue
                report.n_spans_retired += 1
                report.retired_by_label[str(span.get("label"))] += 1
                for name in failed:
                    report.retired_by_check[f"{span.get('label')}:{name}"] += 1
                if move_to_ignore:
                    moved.append({**span, "reason": QUALITY_REASON, "failed_checks": failed})

            record["spans"] = kept_gold
            # Keep the two ignore populations distinguishable: third-party PII carries no `reason`.
            record["ignore_spans"] = [*ignored, *moved]
            record["labels"] = sorted({str(span["label"]) for span in kept_gold})
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
    return report


def write_dropped_manifest(retired: Mapping[str, Mapping[int, list[str]]], path: Path) -> None:
    """Mirror every retired span so nothing is lost when a dataset has no `ignore_spans` field."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record_id, spans in retired.items():
            for span_index, failed in spans.items():
                handle.write(
                    json.dumps(
                        {"record_id": record_id, "span_index": span_index, "failed_checks": failed},
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def filter_personas(
    personas_path: Path, filtered_documents_path: Path, out_path: Path
) -> tuple[int, Counter]:
    """Rewrite `personas.json` so `covered_labels` and `pii_by_label` match the filtered documents."""
    labels_by_person: dict[int, set[str]] = {}
    with filtered_documents_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            person = int(record["person_id"])
            labels_by_person.setdefault(person, set()).update(
                str(span["label"]) for span in record.get("spans", ())
            )

    personas = json.loads(personas_path.read_text(encoding="utf-8"))
    dropped_by_label: Counter = Counter()
    for persona in personas:
        covered = labels_by_person.get(int(persona["person_id"]), set())
        for label in set(persona.get("covered_labels", ())) - covered:
            dropped_by_label[label] += 1
        persona["covered_labels"] = sorted(covered)
        persona["pii_by_label"] = {
            label: value
            for label, value in dict(persona.get("pii_by_label", {})).items()
            # GIVENNAME and SURNAME feed the merged NAME label and are never retired.
            if label in covered or label in {"GIVENNAME", "SURNAME"}
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(personas, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(personas), dropped_by_label
