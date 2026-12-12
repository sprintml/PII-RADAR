"""Privy's train split out of the dataset zip as JSONL, with a census of its providers.

Privy ships each split as one JSON array inside a zip; it is decoded incrementally, so the split never sits in memory
whole, and only the fields the adapter (`privy.templatize_privy`) reads are kept.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import IO

from .privy import provider_spans, slot_kind, unwrap_bytes_repr

JSON_CHUNK_CHARS = 1 << 22
# The record fields `prepare_jsonl` keeps; `tokens` / `tags` (Privy's own tokenization) are dropped.
KEPT_RECORD_FIELDS = ("full_text", "masked", "spans", "template_id")


def iter_json_array(stream: IO[str], chunk_chars: int = JSON_CHUNK_CHARS) -> Iterator[object]:
    """The items of one top-level JSON array, decoded incrementally from a text stream."""
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0

    def fill() -> bool:
        nonlocal buffer, position
        chunk = stream.read(chunk_chars)
        if not chunk:
            return False
        buffer = buffer[position:] + chunk
        position = 0
        return True

    def skip(separators: str) -> bool:
        """Advance past whitespace and `separators`; False at the end of the stream."""
        nonlocal position
        while True:
            while position < len(buffer) and (buffer[position].isspace() or buffer[position] in separators):
                position += 1
            if position < len(buffer):
                return True
            if not fill():
                return False

    if not skip(""):
        return
    if buffer[position] != "[":
        raise ValueError(f"expected a JSON array, found {buffer[position]!r}")
    position += 1
    while True:
        if not skip(","):
            raise ValueError("unterminated JSON array")
        if buffer[position] == "]":
            return
        try:
            item, end = decoder.raw_decode(buffer, position)
        except json.JSONDecodeError:
            # The item runs past the buffer: read on and decode it again.
            if not fill():
                raise
            continue
        if end == len(buffer) and fill():
            # A number cut at the buffer's end decodes as a shorter one: decode it again with more text.
            continue
        yield item
        position = end


def compact_record(record: Mapping[str, object]) -> dict[str, object]:
    """The fields the adapter reads, dropping Privy's tokens and tags."""
    return {name: record.get(name) for name in KEPT_RECORD_FIELDS}


def census(records: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Provider counts (with Privy's own label for each) and the share of repr-wrapped and escaped texts."""
    providers: Counter[str] = Counter()
    labels_by_provider: dict[str, Counter[str]] = {}
    n_records = n_bytes_repr = n_escaped = n_mismatch = 0
    for record in records:
        n_records += 1
        unwrapped = unwrap_bytes_repr(str(record.get("full_text") or ""))
        n_escaped += unwrapped is None
        n_bytes_repr += unwrapped is None or unwrapped[1] != 0
        paired = provider_spans(record)
        if isinstance(paired, str):
            n_mismatch += 1
            continue
        for provider, span in paired:
            providers[provider] += 1
            labels_by_provider.setdefault(provider, Counter())[str(span["entity_type"])] += 1
    return {
        "n_records": n_records,
        "n_bytes_repr": n_bytes_repr,
        "n_bytes_repr_escaped": n_escaped,
        "n_provider_mismatch": n_mismatch,
        "providers": {
            name: {"n": n, "privy_labels": dict(labels_by_provider[name].most_common(3)), "kind": slot_kind(name)}
            for name, n in providers.most_common()
        },
    }


def prepare_jsonl(zip_path: Path, member: str, target: Path) -> dict[str, object]:
    """Stream one split's JSON array out of the dataset zip into `target` as JSONL; return the split's census."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.partial")
    with zipfile.ZipFile(zip_path) as archive, archive.open(member) as raw, \
            partial.open("w", encoding="utf-8") as sink:
        stream = io.TextIOWrapper(raw, encoding="utf-8")

        def written() -> Iterator[dict[str, object]]:
            for record in iter_json_array(stream):
                compact = compact_record(record)  # type: ignore[arg-type]
                sink.write(json.dumps(compact, ensure_ascii=False) + "\n")
                yield compact

        summary = census(written())
    partial.replace(target)
    return summary
