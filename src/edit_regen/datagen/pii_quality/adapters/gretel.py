"""Adapter for `gretelai/gretel-pii-masking-en-v1`.

`entities` is a Python repr string with no character offsets, which the pipeline recovers by
locating each value in the text.
"""

from __future__ import annotations

from collections.abc import Iterator

from .base import BaseAdapter, GOLD, RawDocument, RawSpan, shard_filter
from ...common.hf_data import hf_parquet_rows_for

REPO_ID = "gretelai/gretel-pii-masking-en-v1"
COLUMNS = ("uid", "text", "entities", "domain", "document_type")


class GretelPIIAdapter(BaseAdapter):
    """One span per (entity, type) pair, since an entity may be labelled several ways."""

    name = "gretel"

    def __init__(self, *, split: str | None = None) -> None:
        self.split = split

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        from .parsing import parse_python_repr_list

        rows = hf_parquet_rows_for(REPO_ID, columns=COLUMNS, split=self.split)
        for index, row in enumerate(rows):
            if not shard_filter(index, num_shards=num_shards, shard_index=shard_index):
                continue
            spans: list[RawSpan] = []
            multi_type = 0
            for record in parse_python_repr_list(row.get("entities")):
                value = record.get("entity")
                types = record.get("types") or []
                if not value or not isinstance(types, (list, tuple)):
                    continue
                if len(types) > 1:
                    multi_type += 1
                for entity_type in types:
                    spans.append(RawSpan(label=str(entity_type), value=str(value), annotation_set=GOLD))
            yield RawDocument(
                dataset=self.name,
                record_id=str(row.get("uid", index)),
                text=str(row.get("text") or ""),
                spans=tuple(spans),
                language="en",
                region=None,
                extra={
                    "domain": str(row.get("domain", "")),
                    "document_type": str(row.get("document_type", "")),
                    "multi_type_entities": str(multi_type),
                },
            )
