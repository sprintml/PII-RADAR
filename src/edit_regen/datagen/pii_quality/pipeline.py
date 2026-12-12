"""Turning documents into span verdicts and document findings, in one streaming pass."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date

from .adapters.base import RawDocument, RawSpan
from .annotations import check_span_text_match, check_overlaps, check_whitespace_edges, locate
from .coherence import region_conflict
from .regions import resolve_region
from .registry import validate_value
from .sweep import sweep_unannotated
from .taxonomy import Kind, kind_for
from .verdict import CheckResult, Status, ValueContext, Verdict, worst

DEFAULT_REFERENCE_DATE = date(2026, 1, 1)


@dataclass(frozen=True)
class SpanVerdict:
    """One annotated span, judged on its value and on its annotation."""

    dataset: str
    record_id: str
    span_index: int
    label: str
    kind: Kind
    value: str
    annotation_set: str
    start: int | None
    end: int | None
    language: str | None
    region: str | None
    value_verdict: Verdict
    annotation_checks: tuple[CheckResult, ...]
    region_source: str | None = None

    @property
    def status(self) -> Status:
        """The span's overall status: the worse of its value and its annotation."""
        return worst([self.value_verdict.status, *(c.status for c in self.annotation_checks)])

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return (
            *self.value_verdict.failed_checks,
            *(c.name for c in self.annotation_checks if c.status is Status.INVALID),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "record_id": self.record_id,
            "span_index": self.span_index,
            "label": self.label,
            "kind": str(self.kind),
            "value": self.value,
            "annotation_set": self.annotation_set,
            "start": self.start,
            "end": self.end,
            "language": self.language,
            "region": self.region,
            "region_source": self.region_source,
            "status": str(self.status),
            "value_status": str(self.value_verdict.status),
            "checks": [c.as_dict() for c in self.value_verdict.checks],
            "annotation_checks": [c.as_dict() for c in self.annotation_checks],
        }


@dataclass
class DocumentFinding:
    """Something wrong with a record as a whole rather than with one span."""

    dataset: str
    record_id: str
    finding: str
    detail: str = ""
    evidence: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "record_id": self.record_id,
            "finding": self.finding,
            "detail": self.detail,
            "evidence": self.evidence,
        }


def _sibling_values(document: RawDocument, kinds_by_index: Sequence[Kind]) -> dict[Kind, tuple[str, ...]]:
    """Every value on the record, grouped by kind, for the cross-field checks."""
    grouped: dict[Kind, list[str]] = {}
    for span, kind in zip(document.spans, kinds_by_index):
        grouped.setdefault(kind, []).append(span.value)
    return {kind: tuple(values) for kind, values in grouped.items()}


def validate_document(
    document: RawDocument,
    *,
    taxonomy_key: str,
    reference_date: date = DEFAULT_REFERENCE_DATE,
    warned_labels: set[str] | None = None,
    run_sweep: bool = True,
) -> tuple[list[SpanVerdict], list[DocumentFinding]]:
    """Judge every span on one document and collect its document-level findings."""
    kinds = [kind_for(taxonomy_key, span.label, warned=warned_labels) for span in document.spans]
    siblings = _sibling_values(document, kinds)
    resolution = resolve_region(
        region=document.region,
        locale=document.locale,
        language=document.language,
        country_values=siblings.get(Kind.COUNTRY, ()),
        phone_values=siblings.get(Kind.PHONE, ()),
        iban_values=siblings.get(Kind.IBAN, ()) + siblings.get(Kind.ACCOUNT_NUMBER, ()),
        zipcode_values=siblings.get(Kind.ZIPCODE, ()),
    )
    region = resolution.region

    verdicts: list[SpanVerdict] = []
    findings: list[DocumentFinding] = []
    located_offsets: list[tuple[int, int]] = []
    resolved_spans: list[RawSpan] = []

    for index, (span, kind) in enumerate(zip(document.spans, kinds)):
        annotation_checks = [check_whitespace_edges(span)]
        start, end = span.start, span.end
        if document.text is not None:
            if span.has_offsets:
                annotation_checks.append(check_span_text_match(document.text, span))
            else:
                # Offset-less datasets: locate the value so later stages have real spans to use.
                hits, result = locate(document.text, span.value, kind, located_offsets)
                annotation_checks.append(result)
                if hits:
                    start, end = hits[0]
                    located_offsets.append(hits[0])
        resolved_spans.append(
            RawSpan(
                label=span.label,
                value=span.value,
                start=start,
                end=end,
                annotation_set=span.annotation_set,
            )
        )
        context = ValueContext(
            dataset=document.dataset,
            label=span.label,
            kind=kind,
            reference_date=reference_date,
            language=document.language,
            script=document.script,
            region=region,
            region_source=resolution.source,
            locale=document.locale,
            document_text=document.text,
            span=(start, end) if start is not None and end is not None else None,
            sibling_values=siblings,
        )
        verdicts.append(
            SpanVerdict(
                dataset=document.dataset,
                record_id=document.record_id,
                span_index=index,
                label=span.label,
                kind=kind,
                value=span.value,
                annotation_set=span.annotation_set,
                start=start,
                end=end,
                language=document.language,
                region=region,
                value_verdict=validate_value(span.value, context),
                annotation_checks=tuple(annotation_checks),
                region_source=resolution.source,
            )
        )

    conflict = region_conflict(region, resolution.signals)
    if conflict is not None:
        name, evidence = conflict
        findings.append(
            DocumentFinding(
                document.dataset,
                document.record_id,
                name,
                "the record's own fields name more than one country",
                dict(evidence),
            )
        )

    for overlap in check_overlaps(resolved_spans):
        findings.append(
            DocumentFinding(document.dataset, document.record_id, "span_overlap", overlap.detail, dict(overlap.evidence))
        )
    if run_sweep and document.text is not None:
        for missing in sweep_unannotated(document, located=located_offsets):
            findings.append(
                DocumentFinding(
                    document.dataset,
                    document.record_id,
                    "missing_annotation",
                    f"unannotated {missing.kind}",
                    missing.as_dict(),
                )
            )
    return verdicts, findings


def iter_validated(
    documents: Iterator[RawDocument],
    *,
    taxonomy_key: str,
    reference_date: date = DEFAULT_REFERENCE_DATE,
    warned_labels: set[str] | None = None,
    run_sweep: bool = True,
) -> Iterator[tuple[RawDocument, list[SpanVerdict], list[DocumentFinding]]]:
    """Stream documents through validation without materializing the corpus."""
    for document in documents:
        verdicts, findings = validate_document(
            document,
            taxonomy_key=taxonomy_key,
            reference_date=reference_date,
            warned_labels=warned_labels,
            run_sweep=run_sweep,
        )
        yield document, verdicts, findings
