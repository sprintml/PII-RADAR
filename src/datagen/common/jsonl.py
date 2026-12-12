"""Line-delimited JSON readers and writers, plain or gzip."""

from __future__ import annotations

import gzip
import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO

DEFAULT_TEMPLATE_KEYS = ("template_ref", "template")


def open_text(path: Path, mode: str, *, gzipped: bool | None = None) -> IO[str]:
    """`path` as UTF-8 text, through gzip when `gzipped` (by default: when it ends in `.gz`)."""
    if gzipped if gzipped is not None else path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def read_jsonl(path: Path) -> Iterator[dict]:
    """One object per real newline, blank lines skipped; `splitlines` would also split on U+2028."""
    with open_text(Path(path), "r") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(
    rows: Iterable[Mapping[str, object]], path: Path, *, atomic: bool = False, sort_keys: bool = False
) -> int:
    """Write `rows` one per line; returns the row count. `atomic` writes `.partial` then renames."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_name(path.name + ".partial") if atomic else path
    count = 0
    with open_text(target, "w", gzipped=path.suffix == ".gz") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=sort_keys) + "\n")
            count += 1
    if atomic:
        os.replace(target, path)
    return count


def template_key(record: Mapping[str, object], key_fields: Sequence[str] = DEFAULT_TEMPLATE_KEYS) -> object | None:
    """The first truthy value among `key_fields`, or None when the record names no template."""
    for key in key_fields:
        value = record.get(key)
        if value:
            return value
    return None


def iter_deduplicated(
    path: Path, *, key_fields: Sequence[str] = DEFAULT_TEMPLATE_KEYS, limit: int | None = None
) -> Iterator[dict]:
    """Records of a JSONL file, keeping only the first record per template key."""
    seen: set[object] = set()
    kept = 0
    for record in read_jsonl(path):
        key = template_key(record, key_fields)
        if key is not None:
            if key in seen:
                continue
            seen.add(key)
        yield record
        kept += 1
        if limit is not None and kept >= limit:
            return
