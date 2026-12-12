"""The `RawDocument` representation every dataset is read into, and the adapter registry."""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

GOLD = "gold"
IGNORE = "ignore"

_Row = TypeVar("_Row")


@dataclass(frozen=True)
class RawSpan:
    """One annotation. `start`/`end` are None for datasets that ship no offsets."""

    label: str
    value: str
    start: int | None = None
    end: int | None = None
    annotation_set: str = GOLD
    # Source-side facts a downstream exporter may want to keep (section, sanitization option, ...).
    extra: Mapping[str, str] = field(default_factory=dict)

    @property
    def has_offsets(self) -> bool:
        return self.start is not None and self.end is not None


@dataclass(frozen=True)
class RawDocument:
    """One record. `text` is None for profile-only sources, which have values but no document."""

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


class BaseAdapter:
    """Reads one dataset into `RawDocument`s, shardably and without materializing it.

    `iter_documents` is shard-then-limit over a subclass's `_iter_all`.
    """

    name: str

    def iter_documents(
        self, *, limit: int | None = None, num_shards: int = 1, shard_index: int = 0
    ) -> Iterator[RawDocument]:
        return take(self._iter_all(num_shards=num_shards, shard_index=shard_index), limit)

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        raise NotImplementedError


def in_shard(rows: Iterable[_Row], *, num_shards: int, shard_index: int) -> Iterator[tuple[int, _Row]]:
    """`(index, row)` for the rows of this shard, `index` counting every row of `rows`.

    Row `index` belongs to shard `index % num_shards` (every row when `num_shards <= 1`): modulo, so shards stay
    balanced on any prefix.
    """
    for index, row in enumerate(rows):
        if num_shards <= 1 or index % num_shards == shard_index:
            yield index, row


def take(iterator: Iterator[RawDocument], limit: int | None) -> Iterator[RawDocument]:
    """Yield at most `limit` documents. Applied after sharding so `--limit` means per-shard."""
    if limit is None:
        yield from iterator
        return
    for count, document in enumerate(iterator):
        if count >= limit:
            return
        yield document


# Imported lazily, so reading a local corpus never pulls in `datasets` or torch.
_ADAPTER_SPECS: Mapping[str, tuple[str, str]] = {
    "corpora": (".corpora", "CorpusDirAdapter"),
    "profiles": (".profiles", "ProfileAdapter"),
    "mockaroo": (".mockaroo", "MockarooAdapter"),
    "openpii_upstream": (".openpii_upstream", "OpenPIIUpstreamAdapter"),
    "privasis_zero": (".privasis_zero", "PrivasisZeroAdapter"),
    "nemotron": (".nemotron", "NemotronPIIAdapter"),
    "gretel": (".gretel", "GretelPIIAdapter"),
    "typica_fr": (".typica_fr", "TypicaFrAdapter"),
    "roberta_synth": (".conll", "ConllBioAdapter"),
}


def list_adapters() -> tuple[str, ...]:
    return tuple(sorted(_ADAPTER_SPECS))


def get_adapter(adapter: str, /, **kwargs: object) -> BaseAdapter:
    """Construct an adapter by name; positional-only because adapters take their own `name` keyword."""
    spec = _ADAPTER_SPECS.get(adapter)
    if spec is None:
        raise KeyError(f"unknown adapter {adapter!r}; choose from {list_adapters()}")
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
