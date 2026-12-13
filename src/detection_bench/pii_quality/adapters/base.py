"""The `RawDocument` representation every benchmark is read into, and the adapter registry."""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

GOLD = "gold"
IGNORE = "ignore"


@dataclass(frozen=True)
class RawSpan:
    """One annotation. `start`/`end` are None where the dataset never located the value in the text."""

    label: str
    value: str
    start: int | None = None
    end: int | None = None
    annotation_set: str = GOLD
    # Source-side facts a downstream exporter may want to keep (section, sanitization option, ...).
    extra: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RawDocument:
    """One record of a benchmark with its spans."""

    dataset: str
    record_id: str
    spans: tuple[RawSpan, ...]
    text: str | None = None
    split: str = "train"
    language: str | None = None
    script: str | None = None
    region: str | None = None
    locale: str | None = None
    extra: Mapping[str, str] = field(default_factory=dict)

    @property
    def gold_spans(self) -> tuple[RawSpan, ...]:
        return tuple(s for s in self.spans if s.annotation_set == GOLD)

    @property
    def ignore_spans(self) -> tuple[RawSpan, ...]:
        return tuple(s for s in self.spans if s.annotation_set == IGNORE)


class BaseAdapter:
    """Reads one dataset into `RawDocument`s without materializing it, capped at `limit` documents."""

    name: str

    def iter_documents(self, *, limit: int | None = None) -> Iterator[RawDocument]:
        return take(self._iter_all(), limit)

    def _iter_all(self) -> Iterator[RawDocument]:
        raise NotImplementedError


def take(iterator: Iterator[RawDocument], limit: int | None) -> Iterator[RawDocument]:
    """Yield at most `limit` documents."""
    if limit is None:
        yield from iterator
        return
    for count, document in enumerate(iterator):
        if count >= limit:
            return
        yield document


# The adapters `benchmarks.registry` names, imported lazily so reading one benchmark never pulls in another's stack.
_ADAPTER_SPECS: Mapping[str, tuple[str, str]] = {
    "openpii_upstream": (".openpii_upstream", "OpenPIIUpstreamAdapter"),
    "privasis_zero": (".privasis_zero", "PrivasisZeroAdapter"),
    "nemotron": (".nemotron", "NemotronPIIAdapter"),
    "spy": (".spy", "SpyAdapter"),
    "finer": (".finer", "FinerAdapter"),
    "redact": (".redact", "RedactAdapter"),
}


def get_adapter(adapter: str, /, **kwargs: object) -> BaseAdapter:
    """Construct an adapter by name; positional-only because adapters take their own keywords."""
    spec = _ADAPTER_SPECS.get(adapter)
    if spec is None:
        raise KeyError(f"unknown adapter {adapter!r}; choose from {sorted(_ADAPTER_SPECS)}")
    module_path, class_name = spec
    adapter_class = getattr(importlib.import_module(module_path, package=__package__), class_name)
    return adapter_class(**kwargs)


def spans_from_records(
    records: Sequence[Mapping[str, object]], *, annotation_set: str = GOLD
) -> tuple[RawSpan, ...]:
    """Build spans from `{start, end, label, value}` mappings, tolerating `text` as a value key."""
    spans = []
    for record in records:
        value = record.get("value", record.get("text", record.get("entity")))
        label = record.get("label", record.get("entity_type", record.get("type")))
        if value is None or label is None:
            continue
        start, end = record.get("start"), record.get("end")
        spans.append(
            RawSpan(
                label=str(label),
                value=str(value),
                start=int(start) if start is not None else None,
                end=int(end) if end is not None else None,
                annotation_set=annotation_set,
            )
        )
    return tuple(spans)
