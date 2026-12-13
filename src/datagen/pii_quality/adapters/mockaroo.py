"""Adapter for the Mockaroo CSV batches.

One row per identity, no text, country-mixed; the row's `country` column resolves the region
through the COUNTRY span. Empty cells are skipped.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

from ...common.paths import DATA_DIR

from .base import BaseAdapter, RawDocument, RawSpan, in_shard

# The Mockaroo Generate API download.
DEFAULT_MOCKAROO_PATH = DATA_DIR / "mockaroo" / "merged.csv"


class MockarooAdapter(BaseAdapter):
    """Streams a Mockaroo CSV (the merged file or one raw batch) as profile documents."""

    def __init__(
        self, path: str | Path = DEFAULT_MOCKAROO_PATH, *, name: str = "mockaroo_profiles", language: str = "en"
    ) -> None:
        self.path = Path(path)
        self.name = name
        self.language = language
        if not self.path.exists():
            raise FileNotFoundError(f"no Mockaroo CSV at {self.path}")

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        with self.path.open(encoding="utf-8", newline="") as handle:
            for index, row in in_shard(csv.DictReader(handle), num_shards=num_shards, shard_index=shard_index):
                # The merge adds `row_id`; everything else is a generated value.
                spans = tuple(
                    RawSpan(label=column, value=value.strip())
                    for column, value in row.items()
                    if column != "row_id" and value is not None and value.strip()
                )
                record_id = str(row.get("row_id") or index)
                yield RawDocument(self.name, record_id, spans, text=None, language=self.language)
