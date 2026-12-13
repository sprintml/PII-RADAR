"""A streaming, column-pruning parquet reader for datasets in the Hugging Face hub cache."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from .env import DEFAULT_HF_HOME

ROW_GROUP_BATCH = 2_000


def hf_dataset_files(repo_id: str, *, pattern: str = "*.parquet", split: str | None = None) -> list[Path]:
    """Locate a cached dataset's files, downloading the repo if it is not cached yet."""
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(repo_id=repo_id, repo_type="dataset"))
    files = sorted(root.rglob(pattern))
    if split is not None:
        files = [f for f in files if split in f.name]
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} for {repo_id} under {root}")
    return files


def iter_parquet_rows(paths: Sequence[Path], *, columns: Sequence[str] | None = None) -> Iterator[Mapping[str, object]]:
    """Stream rows as dicts. Column pruning is what keeps a multi-gigabyte file affordable."""
    import pyarrow.parquet as pq

    for path in sorted(paths):
        parquet_file = pq.ParquetFile(path)
        available = set(parquet_file.schema_arrow.names)
        wanted = [c for c in columns if c in available] if columns else None
        for batch in parquet_file.iter_batches(batch_size=ROW_GROUP_BATCH, columns=wanted):
            yield from batch.to_pylist()


def hf_parquet_rows_for(
    repo_id: str, *, columns: Sequence[str] | None = None, split: str | None = None
) -> Iterator[Mapping[str, object]]:
    """Stream one hub dataset's rows, resolving its cached files first."""
    return iter_parquet_rows(hf_dataset_files(repo_id, split=split), columns=columns)
