"""Adapters for the Hugging Face datasets read from the local hub cache."""

from __future__ import annotations

import ast
import json
import os
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import MappingProxyType

from ...common.env import DEFAULT_HF_HOME
from ...common.hf_data import hf_parquet_rows_for

from .base import BaseAdapter, RawDocument, RawSpan, in_shard, spans_from_records
from .parsing import bio_to_spans, detokenize, parse_python_repr_list, read_conll

OCCURRENCE_SUFFIX_RE = re.compile(r"_\d+$")
# ai4privacy releases may spell `language` out in full; the corpora use ISO codes.
LANGUAGE_CODE_BY_NAME = MappingProxyType(
    {"english": "en", "french": "fr", "german": "de", "italian": "it", "spanish": "es", "dutch": "nl"}
)


def _snapshot_files(repo_id: str, filename: str) -> list[Path]:
    """Every file called `filename` in the cached snapshot of a hub dataset, sorted."""
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(repo_id=repo_id, repo_type="dataset"))
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"no {filename} under {root}")
    return matches


class _ParquetAdapter(BaseAdapter):
    """A hub dataset streamed from its cached parquet files, one document per row."""

    repo_id: str
    columns: tuple[str, ...]

    def __init__(self, *, split: str | None = None) -> None:
        self.split = split

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        rows = hf_parquet_rows_for(self.repo_id, columns=self.columns, split=self.split)
        for index, row in in_shard(rows, num_shards=num_shards, shard_index=shard_index):
            yield self._document(row, index)

    def _document(self, row: Mapping[str, object], index: int) -> RawDocument:
        raise NotImplementedError


class NemotronPIIAdapter(_ParquetAdapter):
    """`nvidia/Nemotron-PII`: offsets are present and `locale` pins the region. Spans arrive as a Python repr
    string, so they need `ast.literal_eval`, not `json.loads`."""

    name = "nemotron"
    repo_id = "nvidia/Nemotron-PII"
    columns = ("uid", "locale", "text", "spans", "domain", "document_type", "document_format")

    def _document(self, row: Mapping[str, object], index: int) -> RawDocument:
        return RawDocument(
            dataset=self.name,
            record_id=str(row.get("uid", index)),
            text=str(row.get("text") or ""),
            spans=spans_from_records(parse_python_repr_list(row.get("spans"))),
            language="en",
            locale=str(row.get("locale") or "") or None,
            extra={key: str(row.get(key, "")) for key in ("domain", "document_type", "document_format")},
        )


class GretelPIIAdapter(_ParquetAdapter):
    """`gretelai/gretel-pii-masking-en-v1`: `entities` is a Python repr string with no character offsets, which the
    pipeline recovers by locating each value in the text. One span per (entity, type) pair, since an entity may be
    labeled several ways."""

    name = "gretel"
    repo_id = "gretelai/gretel-pii-masking-en-v1"
    columns = ("uid", "text", "entities", "domain", "document_type")

    def _document(self, row: Mapping[str, object], index: int) -> RawDocument:
        spans: list[RawSpan] = []
        multi_type = 0
        for record in parse_python_repr_list(row.get("entities")):
            value, types = record.get("entity"), record.get("types") or []
            if not value or not isinstance(types, (list, tuple)):
                continue
            if len(types) > 1:
                multi_type += 1
            spans.extend(RawSpan(label=str(entity_type), value=str(value)) for entity_type in types)
        return RawDocument(
            dataset=self.name,
            record_id=str(row.get("uid", index)),
            text=str(row.get("text") or ""),
            spans=tuple(spans),
            language="en",
            extra={
                "domain": str(row.get("domain", "")),
                "document_type": str(row.get("document_type", "")),
                "multi_type_entities": str(multi_type),
            },
        )


class TypicaFrAdapter(_ParquetAdapter):
    """`TypicaAI/pii-masking-60k_fr`, a French ai4privacy-style corpus; region FR enables the region-dependent
    checks. Offsets come from `span_labels` triples; `O` segments are skipped and the per-document occurrence
    suffix (`LASTNAME_1`) is stripped before mapping."""

    name = "typica_fr"
    repo_id = "TypicaAI/pii-masking-60k_fr"
    columns = ("unmasked_text", "span_labels", "privacy_mask")

    def _document(self, row: Mapping[str, object], index: int) -> RawDocument:
        text = str(row.get("unmasked_text") or "")
        triples = row.get("span_labels")
        if isinstance(triples, str):
            # A list of lists, so the dict-oriented `parse_python_repr_list` does not fit.
            raw, triples = triples, []
            for parser in (ast.literal_eval, json.loads):
                try:
                    parsed = parser(raw)
                except (ValueError, SyntaxError):
                    continue
                if isinstance(parsed, (list, tuple)):
                    triples = list(parsed)
                    break
        spans = []
        for triple in triples if isinstance(triples, (list, tuple)) else ():
            if not isinstance(triple, (list, tuple)) or len(triple) != 3 or triple[2] == "O":
                continue
            start, end, label = int(triple[0]), int(triple[1]), OCCURRENCE_SUFFIX_RE.sub("", str(triple[2]))
            spans.append(RawSpan(label=label, value=text[start:end], start=start, end=end))
        return RawDocument(
            dataset=self.name,
            record_id=str(index),
            text=text,
            spans=tuple(spans),
            language="fr",
            script="Latn",
            region="FR",
        )


def language_code(raw: object) -> str | None:
    """ISO code for a language given as a code or an English name; unknown names pass through lowercased."""
    text = str(raw or "").strip()
    if not text:
        return None
    return LANGUAGE_CODE_BY_NAME.get(text.lower(), text.lower())


class OpenPIIUpstreamAdapter(BaseAdapter):
    """Upstream ai4privacy `pii-masking-openpii-1.5m`: `source_text` plus its `privacy_mask` spans, with region and
    script per row. The ISO `region` column lets region-dependent checks run at full strength. Read line by line
    from the cached JSONL rather than through `datasets.load_dataset`."""

    name = "openpii_upstream"

    def __init__(self, *, split: str = "train") -> None:
        self.split = split

    def _lines(self) -> Iterator[tuple[Path, str]]:
        """Every non-blank line of every split file, with the file it came from."""
        filename = {"validation": "validation.jsonl"}.get(self.split, "train.jsonl")
        for path in _snapshot_files("ai4privacy/pii-masking-openpii-1.5m", filename):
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


class ConllBioAdapter(BaseAdapter):
    """`tursunait/roberta-pii-synth` CoNLL token-BIO files. Spans are rebuilt over a detokenized string, so documents
    are marked `detokenized` and a span/text mismatch is not a dataset defect."""

    def __init__(
        self, *, split: str = "train", repo_id: str = "tursunait/roberta-pii-synth", name: str = "roberta_synth"
    ) -> None:
        self.name = name
        self.split = split
        self.repo_id = repo_id

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        filename = {"validation": "pii.val.conll", "test": "pii.test.conll"}.get(self.split, "pii.train.conll")
        sentences = read_conll(_snapshot_files(self.repo_id, filename)[0])
        for index, (tokens, tags) in in_shard(sentences, num_shards=num_shards, shard_index=shard_index):
            text, offsets = detokenize(tokens)
            records, ill_formed = bio_to_spans(tags, offsets, text)
            yield RawDocument(
                dataset=self.name,
                record_id=f"{self.split}:{index}",
                text=text,
                split=self.split,
                spans=spans_from_records(records),
                language="en",
                script="Latn",
                extra={"detokenized": "1", "bio_ill_formed": str(ill_formed)},
            )
