"""Adapter for `TypicaAI/pii-masking-60k_fr`.

Offsets come from `span_labels` triples; `O` segments are skipped and the per-document occurrence
suffix (`LASTNAME_1`) is stripped before mapping.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from .base import BaseAdapter, GOLD, RawDocument, RawSpan, shard_filter
from ...common.hf_data import hf_parquet_rows_for

REPO_ID = "TypicaAI/pii-masking-60k_fr"
COLUMNS = ("unmasked_text", "span_labels", "privacy_mask")
OUTSIDE_LABEL = "O"
OCCURRENCE_SUFFIX_RE = re.compile(r"_\d+$")


class TypicaFrAdapter(BaseAdapter):
    """French ai4privacy-style corpus. Region is FR, which enables the region-dependent checks."""

    name = "typica_fr"

    def __init__(self, *, split: str | None = None) -> None:
        self.split = split

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:

        rows = hf_parquet_rows_for(REPO_ID, columns=COLUMNS, split=self.split)
        for index, row in enumerate(rows):
            if not shard_filter(index, num_shards=num_shards, shard_index=shard_index):
                continue
            text = str(row.get("unmasked_text") or "")
            yield RawDocument(
                dataset=self.name,
                record_id=str(index),
                text=text,
                spans=tuple(_spans_from_triples(row.get("span_labels"), text)),
                language="fr",
                script="Latn",
                region="FR",
            )


def _spans_from_triples(raw: object, text: str) -> list[RawSpan]:
    """Turn `[[start, end, label], ...]` into spans, dropping the `O` segments."""
    triples = raw
    if isinstance(triples, str):
        parsed = parse_python_repr_list_of_lists(triples)
        triples = parsed
    if not isinstance(triples, (list, tuple)):
        return []
    spans = []
    for triple in triples:
        if not isinstance(triple, (list, tuple)) or len(triple) != 3:
            continue
        start, end, label = triple
        if label == OUTSIDE_LABEL:
            continue
        spans.append(
            RawSpan(
                label=OCCURRENCE_SUFFIX_RE.sub("", str(label)),
                value=text[int(start) : int(end)],
                start=int(start),
                end=int(end),
                annotation_set=GOLD,
            )
        )
    return spans


def parse_python_repr_list_of_lists(raw: str) -> list:
    """`span_labels` is a list of lists, so the dict-oriented shared parser does not fit."""
    import ast
    import json

    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(raw)
        except (ValueError, SyntaxError):
            continue
        if isinstance(parsed, (list, tuple)):
            return list(parsed)
    return []
