"""Turning documents into span verdicts and document findings, in one streaming pass."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date

from .adapters.base import RawDocument
from .annotations import check_span_text_match, check_whitespace_edges, locate, overlapping_pairs, sweep_unannotated
from .coherence import region_conflict
from .regions import resolve_region
from .registry import validate_value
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
        """The worse of the value's status and the annotation's."""
        return worst([self.value_verdict.status, *(c.status for c in self.annotation_checks)])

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
        return dataclasses.asdict(self)


def validate_document(
    document: RawDocument,
    *,
    taxonomy_key: str,
    reference_date: date = DEFAULT_REFERENCE_DATE,
    warned_labels: set[str] | None = None,
    run_sweep: bool = True,
) -> tuple[list[SpanVerdict], list[DocumentFinding]]:
    """Judge every span on one document and collect its document-level findings.

    Offset-less datasets get each value located in the text, so later stages have real spans; a located
    occurrence is claimed, and later values of the record may not reuse it.
    """
    kinds = [kind_for(taxonomy_key, span.label, warned=warned_labels) for span in document.spans]
    grouped: dict[Kind, list[str]] = {}
    for span, kind in zip(document.spans, kinds):
        grouped.setdefault(kind, []).append(span.value)
    siblings = {kind: tuple(values) for kind, values in grouped.items()}
    resolution = resolve_region(
        region=document.region,
        locale=document.locale,
        language=document.language,
        country_values=siblings.get(Kind.COUNTRY, ()),
        phone_values=siblings.get(Kind.PHONE, ()),
        iban_values=siblings.get(Kind.IBAN, ()) + siblings.get(Kind.ACCOUNT_NUMBER, ()),
        zipcode_values=siblings.get(Kind.ZIPCODE, ()),
    )

    verdicts: list[SpanVerdict] = []
    located: list[tuple[int, int]] = []
    resolved_spans = []
    for index, (span, kind) in enumerate(zip(document.spans, kinds)):
        annotation_checks = [check_whitespace_edges(span)]
        start, end = span.start, span.end
        if document.text is not None and span.has_offsets:
            annotation_checks.append(check_span_text_match(document.text, span))
        elif document.text is not None:
            hits, result = locate(document.text, span.value, kind, located)
            annotation_checks.append(result)
            if hits:
                start, end = hits[0]
                located.append(hits[0])
        resolved_spans.append(dataclasses.replace(span, start=start, end=end))
        context = ValueContext(
            label=span.label,
            kind=kind,
            reference_date=reference_date,
            language=document.language,
            script=document.script,
            region=resolution.region,
            region_source=resolution.source,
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
                region=resolution.region,
                value_verdict=validate_value(span.value, context),
                annotation_checks=tuple(annotation_checks),
                region_source=resolution.source,
            )
        )

    def finding(name: str, detail: str, evidence: dict[str, object]) -> DocumentFinding:
        return DocumentFinding(document.dataset, document.record_id, name, detail, evidence)

    findings = []
    conflict = region_conflict(resolution.region, resolution.signals)
    if conflict is not None:
        findings.append(finding("region_incoherent", "the record's own fields name more than one country", conflict))
    findings += [finding("span_overlap", detail, evidence) for detail, evidence in overlapping_pairs(resolved_spans)]
    if run_sweep and document.text is not None:
        findings += [
            finding("missing_annotation", f"unannotated {missing['kind']}", missing)
            for missing in sweep_unannotated(document, located=located)
        ]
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
