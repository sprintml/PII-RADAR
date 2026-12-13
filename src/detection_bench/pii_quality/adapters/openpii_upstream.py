"""Adapter for the ai4privacy JSONL datasets (`pii-masking-300k`), read line by line from the cached JSONL.

`benchmarks.registry` names the repository, the split and the files to read.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType

from ...common.env import DEFAULT_HF_HOME
from .base import BaseAdapter, RawDocument, spans_from_records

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

    def __init__(self, *, repo_id: str, split: str, file_glob: str, allow_patterns: tuple[str, ...]) -> None:
        self.repo_id = repo_id
        self.split = split
        self.file_glob = file_glob
        self.allow_patterns = allow_patterns

    def _paths(self) -> list[Path]:
        os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(repo_id=self.repo_id, repo_type="dataset", allow_patterns=list(self.allow_patterns))
        )
        matches = sorted(root.glob(self.file_glob))
        if not matches:
            raise FileNotFoundError(f"no {self.file_glob} under {root}")
        return matches

    def _iter_all(self) -> Iterator[RawDocument]:
        index = -1
        for path in self._paths():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    index += 1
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
                        spans=spans_from_records(record.get("privacy_mask") or ()),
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
