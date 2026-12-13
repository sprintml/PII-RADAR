"""Adapter for the ai4privacy JSONL datasets: upstream `pii-masking-openpii-1.5m` and `pii-masking-300k`.

Ships an ISO `region` column (1.5m) or a language name (300k), so region-dependent checks run at full
strength. Read line by line from the cached JSONL rather than through `datasets.load_dataset`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType

from ...common.env import DEFAULT_HF_HOME

from .base import BaseAdapter, GOLD, RawDocument, shard_filter, spans_from_records

REPO_ID = "ai4privacy/pii-masking-openpii-1.5m"
PII_MASKING_300K_REPO_ID = "ai4privacy/pii-masking-300k"
SPLIT_FILENAMES = {"train": "train.jsonl", "validation": "validation.jsonl"}
# The 300k repo keeps one JSONL per language under data/<split>/.
PII_MASKING_300K_GLOB_BY_SPLIT = MappingProxyType(
    {"train": "data/train/*.jsonl", "validation": "data/validation/*.jsonl"}
)
# pii-masking-300k spells `language` out in full; the corpora use ISO codes.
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

    def __init__(
        self,
        *,
        split: str = "train",
        repo_id: str = REPO_ID,
        file_glob: str | None = None,
        allow_patterns: tuple[str, ...] | None = None,
    ) -> None:
        self.split = split
        self.repo_id = repo_id
        self.file_glob = file_glob
        self.allow_patterns = allow_patterns
        self.dropped_spans = 0

    def _paths(self) -> list[Path]:
        os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                repo_id=self.repo_id,
                repo_type="dataset",
                allow_patterns=list(self.allow_patterns) if self.allow_patterns else None,
            )
        )
        if self.file_glob is not None:
            matches = sorted(root.glob(self.file_glob))
        else:
            filename = SPLIT_FILENAMES.get(self.split, SPLIT_FILENAMES["train"])
            matches = sorted(root.rglob(filename))
        if not matches:
            raise FileNotFoundError(f"no {self.file_glob or filename} under {root}")
        return matches

    def _path(self) -> Path:
        return self._paths()[0]

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        index = -1
        for path in self._paths():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    index += 1
                    if not shard_filter(index, num_shards=num_shards, shard_index=shard_index):
                        continue
                    record = json.loads(line)
                    record_id = record.get("uid")
                    if record_id is None:
                        # The 300k ids repeat across language files, so the file stem disambiguates.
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
