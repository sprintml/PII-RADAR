"""Adapter for upstream ai4privacy `pii-masking-openpii-1.5m`.

Ships an ISO `region` column, so region-dependent checks run at full strength. Read line by line from the cached
JSONL rather than through `datasets.load_dataset`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType

from ...common.env import DEFAULT_HF_HOME

from .base import BaseAdapter, GOLD, RawDocument, in_shard, spans_from_records

REPO_ID = "ai4privacy/pii-masking-openpii-1.5m"
SPLIT_FILENAMES = {"train": "train.jsonl", "validation": "validation.jsonl"}
# ai4privacy releases may spell `language` out in full; the corpora use ISO codes.
LANGUAGE_CODE_BY_NAME = MappingProxyType(
    {"english": "en", "french": "fr", "german": "de", "italian": "it", "spanish": "es", "dutch": "nl"}
)


def language_code(raw: object) -> str | None:
    """ISO code for a language given as a code or an English name; unknown names pass through lowercased."""
    text = str(raw or "").strip()
    if not text:
        return None
    return LANGUAGE_CODE_BY_NAME.get(text.lower(), text.lower())


class OpenPIIUpstreamAdapter(BaseAdapter):
    """Streams `source_text` plus its `privacy_mask` spans, with region and script per row."""

    name = "openpii_upstream"

    def __init__(self, *, split: str = "train") -> None:
        self.split = split

    def _paths(self) -> list[Path]:
        os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(repo_id=REPO_ID, repo_type="dataset"))
        filename = SPLIT_FILENAMES.get(self.split, SPLIT_FILENAMES["train"])
        matches = sorted(root.rglob(filename))
        if not matches:
            raise FileNotFoundError(f"no {filename} under {root}")
        return matches

    def _lines(self) -> Iterator[tuple[Path, str]]:
        """Every non-blank line of every split file, with the file it came from."""
        for path in self._paths():
            with path.open(encoding="utf-8") as handle:
                yield from ((path, line) for line in handle if line.strip())

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        for index, (path, line) in in_shard(self._lines(), num_shards=num_shards, shard_index=shard_index):
            record = json.loads(line)
            record_id = record.get("uid")
            if record_id is None:
                # Ids may repeat across files, so the file stem disambiguates.
                record_id = f"{path.stem}:{record.get('id', index)}"
            yield RawDocument(
                dataset=self.name,
                record_id=str(record_id),
                text=str(record.get("source_text") or ""),
                split=self.split,
                spans=spans_from_records(record.get("privacy_mask") or (), annotation_set=GOLD),
                language=language_code(record.get("language")),
                script=record.get("script"),
                region=record.get("region"),
                extra={
                    "source_dataset": str(record.get("source_dataset", "")),
                    "language_name": str(record.get("language", "")),
                    "set": str(record.get("set", "")),
                    "file": path.name,
                },
            )
