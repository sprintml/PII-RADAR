"""The upstream Hugging Face datasets and a streaming, column-pruning parquet reader for the hub cache."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from .env import DEFAULT_HF_HOME
from .paths import DATA_DIR

PRIVY_TRAIN_MEMBER = "train-small.json"
# The default HF home on /storage3 was full (2026-10-10), so the Gretel and Privy snapshots live in their own cache.
EXTRA_HF_CACHE = DATA_DIR / "hf_datasets" / "hub"


def hf_dataset_files(
    repo_id: str, *, pattern: str = "*.parquet", split: str | None = None, cache_dir: Path | None = None
) -> list[Path]:
    """Locate a cached dataset's files, downloading the repo if it is not cached yet."""
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(repo_id=repo_id, repo_type="dataset", cache_dir=cache_dir))
    files = [f for f in sorted(root.rglob(pattern)) if split is None or split in f.name]
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} for {repo_id} under {root}")
    return files


def iter_parquet_rows(
    paths: Sequence[Path], *, columns: Sequence[str] | None = None, batch_size: int = 2_000
) -> Iterator[Mapping[str, object]]:
    """Stream rows as dicts. Column pruning is what keeps a multi-gigabyte file affordable."""
    import pyarrow.parquet as pq

    for path in sorted(paths):
        parquet_file = pq.ParquetFile(path)
        available = set(parquet_file.schema_arrow.names)
        wanted = [c for c in columns if c in available] if columns else None
        for batch in parquet_file.iter_batches(batch_size=batch_size, columns=wanted):
            yield from batch.to_pylist()


def hf_parquet_rows_for(
    repo_id: str, *, columns: Sequence[str] | None = None, split: str | None = None, pattern: str = "*.parquet"
) -> Iterator[Mapping[str, object]]:
    """Stream one hub dataset's rows, resolving its cached files first."""
    return iter_parquet_rows(hf_dataset_files(repo_id, pattern=pattern, split=split), columns=columns)


def openpii_train_path() -> Path:
    return hf_dataset_files("ai4privacy/pii-masking-openpii-1.5m", pattern="train.jsonl")[0]


def privasis_corpus_path() -> Path:
    return hf_dataset_files("nvidia/Privasis-Zero", pattern="corpus.parquet")[0]


def gretel_finance_train_path() -> Path:
    """Gretel's synthetic multilingual financial documents, all seven languages."""
    repo_id = "gretelai/synthetic_pii_finance_multilingual"
    return hf_dataset_files(repo_id, pattern="train-00000-of-00001.parquet", cache_dir=EXTRA_HF_CACHE)[0]


def privy_zip_path() -> Path:
    """The zip holding Privy's JSON splits."""
    return hf_dataset_files("beki/privy", pattern="privy-dataset.zip", cache_dir=EXTRA_HF_CACHE)[0]


def privy_train_jsonl_path() -> Path:
    """Where `prepare-privy` writes the small train split as JSONL (Privy ships one JSON array per split in a zip)."""
    return DATA_DIR / "hf_datasets" / "privy" / f"{Path(PRIVY_TRAIN_MEMBER).stem}.jsonl"
