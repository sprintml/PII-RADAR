"""Adapter for the built corpora under `data/detection_bench/corpora/`, the only sources with an `ignore_spans` field."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from ...common.paths import CORPORA_DIR

from .base import BaseAdapter, GOLD, IGNORE, RawDocument, shard_filter, spans_from_records

DOCUMENTS_FILENAME = "documents.jsonl"
METADATA_FILENAME = "metadata.json"

# The corpora draw values from mixed-locale pools, so no corpus pins a region.
REGION_BY_CORPUS: dict[str, str | None] = {}


class CorpusDirAdapter(BaseAdapter):
    """Reads `documents.jsonl` from one corpus directory."""

    def __init__(self, corpus: str, *, corpora_dir: Path | str = CORPORA_DIR) -> None:
        self.name = corpus
        self.corpus_dir = Path(corpora_dir) / corpus
        self.documents_path = self.corpus_dir / DOCUMENTS_FILENAME
        if not self.documents_path.exists():
            raise FileNotFoundError(f"no {DOCUMENTS_FILENAME} in {self.corpus_dir}")

    @property
    def source(self) -> str:
        metadata_path = self.corpus_dir / METADATA_FILENAME
        if not metadata_path.exists():
            return ""
        return str(json.loads(metadata_path.read_text(encoding="utf-8")).get("source", ""))

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        # Iterate real newlines only: `str.splitlines()` would also split on U+2028 inside a string.
        with self.documents_path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if not line.strip() or not shard_filter(index, num_shards=num_shards, shard_index=shard_index):
                    continue
                record = json.loads(line)
                yield RawDocument(
                    dataset=self.name,
                    record_id=str(record["sample_id"]),
                    text=str(record["text"]),
                    spans=(
                        *spans_from_records(record.get("spans", ()), annotation_set=GOLD),
                        *spans_from_records(record.get("ignore_spans", ()), annotation_set=IGNORE),
                    ),
                    language=record.get("language"),
                    script=record.get("script"),
                    region=REGION_BY_CORPUS.get(self.name),
                    extra={
                        "user_id": str(record.get("user_id", "")),
                        "template_ref": str(record.get("template_ref", "")),
                    },
                )
