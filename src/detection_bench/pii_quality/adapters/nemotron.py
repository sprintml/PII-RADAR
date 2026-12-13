"""Adapter for `nvidia/Nemotron-PII`; offsets are present and `locale` pins the region."""

from __future__ import annotations

from collections.abc import Iterator

from .base import BaseAdapter, RawDocument, shard_filter, spans_from_records
from ...common.hf_data import hf_parquet_rows_for

REPO_ID = "nvidia/Nemotron-PII"
COLUMNS = ("uid", "locale", "text", "spans", "domain", "document_type", "document_format")


class NemotronPIIAdapter(BaseAdapter):
    """Spans arrive as a Python repr string, so they need `ast.literal_eval`, not `json.loads`."""

    name = "nemotron"

    def __init__(self, *, split: str | None = None) -> None:
        self.split = split
        self.dropped_spans = 0

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        from .parsing import parse_python_repr_list

        rows = hf_parquet_rows_for(REPO_ID, columns=COLUMNS, split=self.split)
        for index, row in enumerate(rows):
            if not shard_filter(index, num_shards=num_shards, shard_index=shard_index):
                continue
            yield RawDocument(
                dataset=self.name,
                record_id=str(row.get("uid", index)),
                text=str(row.get("text") or ""),
                spans=spans_from_records(parse_python_repr_list(row.get("spans"))),
                language="en",
                locale=str(row.get("locale") or "") or None,
                extra={
                    "domain": str(row.get("domain", "")),
                    "document_type": str(row.get("document_type", "")),
                    "document_format": str(row.get("document_format", "")),
                },
            )
