"""Line-delimited JSON readers and writers, plain or gzip."""

from __future__ import annotations

import gzip
import json
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import IO


def _open_text(path: Path, mode: str, gzipped: bool) -> IO[str]:
    if gzipped:
        return gzip.open(path, mode + "t", encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def read_jsonl(path: Path) -> Iterator[dict]:
    """One object per real newline, blank lines skipped; `splitlines` would also split on U+2028."""
    path = Path(path)
    with _open_text(path, "r", path.suffix == ".gz") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(rows: Iterable[Mapping[str, object]], path: Path, *, atomic: bool = False) -> int:
    """Write `rows` one per line; returns the row count. `atomic` writes `.partial` then renames."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_name(path.name + ".partial") if atomic else path
    count = 0
    with _open_text(target, "w", path.suffix == ".gz") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    if atomic:
        os.replace(target, path)
    return count


def iter_deduplicated(path: Path) -> Iterator[dict]:
    """Records of a JSONL file, keeping only the first record per template key: the record's `template_ref`, else
    its `template`; a record naming neither is always kept."""
    seen: set[object] = set()
    for record in read_jsonl(path):
        key = record.get("template_ref") or record.get("template") or None
        if key is not None:
            if key in seen:
                continue
            seen.add(key)
        yield record
