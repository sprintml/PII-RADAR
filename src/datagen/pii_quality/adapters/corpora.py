"""Adapter for the built corpora under `data/corpora/`, the only sources with an `ignore_spans` field."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from ...common.paths import CORPORA_DIR

from .base import GOLD, IGNORE, BaseAdapter, RawDocument, in_shard, spans_from_records


class CorpusDirAdapter(BaseAdapter):
    """Reads `documents.jsonl` from one corpus directory. The corpora draw values from mixed-locale pools, so no
    corpus pins a region."""

    def __init__(self, corpus: str, *, corpora_dir: Path | str = CORPORA_DIR) -> None:
        self.name = corpus
        self.documents_path = Path(corpora_dir) / corpus / "documents.jsonl"
        if not self.documents_path.exists():
            raise FileNotFoundError(f"no documents.jsonl in {self.documents_path.parent}")

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        # Iterate real newlines only: `str.splitlines()` would also split on U+2028 inside a string.
        with self.documents_path.open(encoding="utf-8") as handle:
            for _, line in in_shard(handle, num_shards=num_shards, shard_index=shard_index):
                if not line.strip():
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
                    extra={
                        "user_id": str(record.get("user_id", "")),
                        "template_ref": str(record.get("template_ref", "")),
                    },
                )
