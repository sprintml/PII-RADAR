"""Turn a benchmark's `RawDocument`s into the corpus record schema and write them with metadata."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..common.env import DATA_UNIVERSE
from ..common.jsonl import write_jsonl
from ..pii_quality.adapters.base import RawDocument, RawSpan, get_adapter
from .gold_prefix import strip_span_prefix
from .labels import eval_label, is_mapped
from .registry import DOCUMENTS_FILENAME, METADATA_FILENAME, BenchmarkSpec

TOP_SOURCE_LABELS = 200
# Source-side span facts kept on the exported span: Privasis section / sanitization option, REDACT disclosure metadata.
SPAN_EXTRA_KEYS = ("section", "sanitization_option", "disclosed", "disclosure_form", "sensitivity_tier")


@dataclass
class ExportStats:
    """Everything `metadata.json` reports about one export."""

    n_documents: int = 0
    n_chars: int = 0
    n_spans: int = 0
    dropped_spans: int = 0
    nested_spans_dropped: int = 0
    span_counts_by_label: Counter = field(default_factory=Counter)
    source_label_counts: Counter = field(default_factory=Counter)
    unmapped_source_labels: Counter = field(default_factory=Counter)
    documents_by_language: Counter = field(default_factory=Counter)


def span_record(span: RawSpan, text: str, taxonomy_key: str) -> dict[str, object] | None:
    """One `{start, end, label, value, source_label, ...}` span, or None when its offsets miss the text.

    Offsets are authoritative for the value (Nemotron's `text` field differs in case for a few thousand
    spans and is an int for a few thousand more); a value that disagrees beyond case marks a broken span.
    """
    if span.start is None or span.end is None:
        return None
    start, end = int(span.start), int(span.end)
    if not (0 <= start < end <= len(text)):
        return None
    value = text[start:end]
    if not value.strip():
        return None
    if not values_agree(span.value, value):
        return None
    section = span.extra.get("section") if span.extra else None
    record: dict[str, object] = {
        "start": start,
        "end": end,
        "label": eval_label(taxonomy_key, span.label, section=section),
        "value": value,
        "source_label": span.label,
    }
    for key in SPAN_EXTRA_KEYS:
        if span.extra and key in span.extra:
            record[key] = span.extra[key]
    return record


def values_agree(annotated: object, sliced: str) -> bool:
    """Whether the annotation's own value names the sliced text, ignoring case and outer whitespace.

    Nemotron differs in case (and ships ints); pii-masking-300k has a few thousand spans whose value is a
    corrupted placeholder such as `TIME_BG(21 o'clock` with offsets to match, and those must not become gold.
    """
    return str(annotated).strip().casefold() == sliced.strip().casefold()


def document_record(document: RawDocument, spec: BenchmarkSpec, doc_idx: int, stats: ExportStats) -> dict[str, object]:
    """The corpus-schema record of one document; gold offsets outside the text are dropped and counted."""
    text = document.text or ""
    spans: list[dict[str, object]] = []
    seen: set[tuple[int, int, str]] = set()
    for span in document.gold_spans:
        record = span_record(span, text, spec.taxonomy_key)
        if record is None:
            stats.dropped_spans += 1
            continue
        if spec.strip_label_prefix:
            record = dict(strip_span_prefix(record))
        key = (int(record["start"]), int(record["end"]), str(record["label"]))
        if key in seen:
            continue
        seen.add(key)
        spans.append(record)
    if spec.drop_nested_same_label:
        kept = drop_nested_same_label(spans)
        stats.nested_spans_dropped += len(spans) - len(kept)
        spans = kept
    for record in spans:
        source_label = str(record["source_label"])
        stats.source_label_counts[source_label] += 1
        if not is_mapped(spec.taxonomy_key, source_label):
            stats.unmapped_source_labels[source_label] += 1
    spans.sort(key=lambda s: (int(s["start"]), int(s["end"]), str(s["label"])))
    ignore_spans = [
        record
        for span in document.ignore_spans
        if (record := span_record(span, text, spec.taxonomy_key)) is not None
    ]
    labels = sorted({str(s["label"]) for s in spans})
    stats.span_counts_by_label.update(labels_of(spans))
    stats.n_spans += len(spans)
    stats.n_chars += len(text)
    stats.documents_by_language[document.language or "unknown"] += 1
    sample_id = f"{spec.name}:{document.record_id}"
    return {
        "sample_id": sample_id,
        "user_id": sample_id,
        "corpus": spec.name,
        "source": spec.source,
        "doc_idx": doc_idx,
        "language": document.language,
        "script": document.script,
        "template_ref": None,
        "labels": labels,
        "text": text,
        "spans": spans,
        "ignore_spans": ignore_spans,
        "meta": {**dict(document.extra), "region": document.region, "locale": document.locale, "split": document.split},
    }


def drop_nested_same_label(spans: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """The spans minus those strictly inside another span of the same eval label; equal offsets never nest."""

    def is_nested(span: Mapping[str, object]) -> bool:
        start, end, label = int(span["start"]), int(span["end"]), span["label"]
        return any(
            other is not span
            and other["label"] == label
            and int(other["start"]) <= start
            and end <= int(other["end"])
            and (int(other["start"]), int(other["end"])) != (start, end)
            for other in spans
        )

    return [span for span in spans if not is_nested(span)]


def labels_of(spans: Iterable[Mapping[str, object]]) -> list[str]:
    return [str(s["label"]) for s in spans]


def iter_records(spec: BenchmarkSpec, stats: ExportStats, *, limit: int | None = None) -> Iterator[dict[str, object]]:
    """Stream the benchmark's records through its adapter, filling `stats` as it goes."""
    adapter = get_adapter(spec.adapter, **spec.adapter_kwargs)
    for doc_idx, document in enumerate(adapter.iter_documents(limit=limit)):
        stats.n_documents += 1
        yield document_record(document, spec, doc_idx, stats)
    stats.dropped_spans += int(getattr(adapter, "dropped_spans", 0))


def build_metadata(spec: BenchmarkSpec, stats: ExportStats, *, git_commit: str | None, limit: int | None) -> dict[str, object]:
    return {
        "benchmark": spec.name,
        "dataset": spec.dataset,
        "data_type": spec.data_type,
        "repo_id": spec.repo_id,
        "adapter": spec.adapter,
        "adapter_kwargs": dict(spec.adapter_kwargs),
        "taxonomy_key": spec.taxonomy_key,
        "data_universe": DATA_UNIVERSE,
        "git_commit": git_commit,
        "limit": limit,
        "expected_documents": spec.expected_documents,
        "n_documents": stats.n_documents,
        "n_chars": stats.n_chars,
        "n_spans": stats.n_spans,
        "dropped_spans": stats.dropped_spans,
        "nested_spans_dropped": stats.nested_spans_dropped,
        "documents_by_language": dict(sorted(stats.documents_by_language.items())),
        "span_counts_by_label": dict(stats.span_counts_by_label.most_common()),
        "source_label_counts": dict(stats.source_label_counts.most_common(TOP_SOURCE_LABELS)),
        "n_distinct_source_labels": len(stats.source_label_counts),
        "unmapped_source_labels": dict(stats.unmapped_source_labels.most_common(TOP_SOURCE_LABELS)),
    }


def export_benchmark(
    spec: BenchmarkSpec, out_dir: Path, *, limit: int | None = None, git_commit: str | None = None
) -> tuple[Path, dict[str, object]]:
    """Write `documents.jsonl` (atomically) and `metadata.json` under `out_dir`; returns both."""
    out_dir = Path(out_dir)
    stats = ExportStats()
    documents_path = out_dir / DOCUMENTS_FILENAME
    write_jsonl(iter_records(spec, stats, limit=limit), documents_path, atomic=True)
    metadata = build_metadata(spec, stats, git_commit=git_commit, limit=limit)
    (out_dir / METADATA_FILENAME).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return documents_path, metadata
