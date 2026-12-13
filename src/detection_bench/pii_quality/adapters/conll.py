"""Adapter for CoNLL token-BIO datasets.

Spans are rebuilt over a detokenized string, so documents are marked `detokenized` and a span/text
mismatch is not a dataset defect.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from ...common.env import DEFAULT_HF_HOME

from .base import BaseAdapter, GOLD, RawDocument, RawSpan, shard_filter

REPO_ID = "tursunait/roberta-pii-synth"
CONLL_FILENAME_BY_SPLIT = {"train": "pii.train.conll", "validation": "pii.val.conll", "test": "pii.test.conll"}


class ConllBioAdapter(BaseAdapter):
    """Rebuilds character spans from BIO tags over detokenized text."""

    def __init__(self, *, split: str = "train", repo_id: str = REPO_ID, name: str = "roberta_synth") -> None:
        self.name = name
        self.split = split
        self.repo_id = repo_id

    def _conll_path(self) -> Path:
        os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(repo_id=self.repo_id, repo_type="dataset"))
        filename = CONLL_FILENAME_BY_SPLIT.get(self.split, CONLL_FILENAME_BY_SPLIT["train"])
        matches = list(root.rglob(filename))
        if not matches:
            raise FileNotFoundError(f"no {filename} in {root}")
        return matches[0]

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        from .parsing import bio_to_spans, detokenize, read_conll

        for index, (tokens, tags) in enumerate(read_conll(self._conll_path())):
            if not shard_filter(index, num_shards=num_shards, shard_index=shard_index):
                continue
            text, offsets = detokenize(tokens)
            records, ill_formed = bio_to_spans(tags, offsets, text)
            yield RawDocument(
                dataset=self.name,
                record_id=f"{self.split}:{index}",
                text=text,
                split=self.split,
                spans=tuple(
                    RawSpan(
                        label=str(record["label"]),
                        value=str(record["value"]),
                        start=int(record["start"]),
                        end=int(record["end"]),
                        annotation_set=GOLD,
                    )
                    for record in records
                ),
                language="en",
                script="Latn",
                extra={"detokenized": "1", "bio_ill_formed": str(ill_formed)},
            )
