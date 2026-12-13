"""Adapter for nlpaueb/finer-139: SEC-filing sentences tagged with 139 XBRL financial-fact labels.

Upstream is a `trust_remote_code` datasets script (`datasets` >= 3.0 refuses it), so the rows come
from the Hub's parquet conversion branch instead; the tag vocabulary comes from the repo's own
`dataset_infos.json`. Sentences are pre-tokenized without whitespace info, so the text is rebuilt
with the heuristic detokenizer and documents are marked `detokenized`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

from ...common.env import DEFAULT_HF_HOME
from .base import BaseAdapter, RawDocument
from .parsing import bio_to_spans, detokenize

REPO_ID = "nlpaueb/finer-139"
PARQUET_REVISION = "refs/convert/parquet"
DATASET_INFOS_FILENAME = "dataset_infos.json"
SPLITS = ("train", "validation", "test")


class FinerAdapter(BaseAdapter):
    """Rebuilds character spans for FiNER-139's integer BIO tags over detokenized sentences."""

    name = "finer"

    def __init__(self, *, split: str = "test") -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.split = split

    def _parquet_paths(self) -> list[Path]:
        from huggingface_hub import snapshot_download

        pattern = f"finer-139/{self.split}/*.parquet"
        root = Path(
            snapshot_download(
                repo_id=REPO_ID, repo_type="dataset", revision=PARQUET_REVISION, allow_patterns=[pattern]
            )
        )
        matches = sorted(root.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"no {pattern} under {root}")
        return matches

    def _tag_names(self) -> list[str]:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=DATASET_INFOS_FILENAME)
        infos = json.loads(Path(path).read_text(encoding="utf-8"))
        info = next(iter(infos.values()))
        return [str(name) for name in info["features"]["ner_tags"]["feature"]["names"]]

    def _iter_all(self) -> Iterator[RawDocument]:
        import pyarrow.parquet as pq

        os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
        tag_names = self._tag_names()
        index = -1
        for path in self._parquet_paths():
            for batch in pq.read_table(path).to_batches():
                for row in batch.to_pylist():
                    index += 1
                    text, offsets = detokenize([str(token) for token in row["tokens"]])
                    tags = [tag_names[int(tag)] for tag in row["ner_tags"]]
                    spans, ill_formed = bio_to_spans(tags, offsets, text)
                    yield RawDocument(
                        dataset=self.name,
                        record_id=str(row.get("id", index)),
                        text=text,
                        split=self.split,
                        spans=tuple(spans),
                        language="en",
                        script="Latn",
                        extra={"detokenized": "1", "bio_ill_formed": str(ill_formed), "file": path.name},
                    )
