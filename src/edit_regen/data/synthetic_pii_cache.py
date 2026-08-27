"""Build, validate, and read memory-mapped synthetic PII token caches."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections import deque
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from src.edit_regen.config import DataArguments

from .synthetic_pii import (
    SyntheticPIIGenerator,
    load_story_templates,
    load_synthetic_profiles,
)


CACHE_SCHEMA_VERSION = 3
CACHE_ALGORITHM = "token-signature-pair-index-v2"
CACHE_DATA_FILENAME = "data.arrow"
CACHE_MANIFEST_FILENAME = "manifest.json"
DEFAULT_PROFILE_BATCH_SIZE = 64
DEFAULT_WRITE_BATCH_SIZE = 128
UINT32_MAX = 2**32 - 1


class _ArrowRows:
    """Small random-access view over an Arrow IPC stream backed by mmap."""

    def __init__(self, path: Path) -> None:
        self._source = pa.memory_map(str(path), "r")
        self._table = pa.ipc.open_stream(self._source).read_all()
        self.column_names = self._table.column_names

    def __len__(self) -> int:
        return self._table.num_rows

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            name: self._table[name][index].as_py() for name in self.column_names
        }

    def column_values(self, name: str, stop: int | None = None) -> list[Any]:
        column = self._table[name]
        if stop is not None:
            column = column.slice(0, stop)
        return column.to_pylist()


def tokenizer_fingerprint(tokenizer: PreTrainedTokenizer) -> str:
    """Return a stable fingerprint of tokenization-affecting state."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        backend_state: Any = json.loads(backend.to_str())
        # Per-call padding/truncation is transient and not tokenizer identity.
        backend_state.pop("truncation", None)
        backend_state.pop("padding", None)
    else:
        get_vocab = getattr(tokenizer, "get_vocab", None)
        backend_state = sorted(get_vocab().items()) if callable(get_vocab) else None

    payload = {
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "backend": backend_state,
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "copy_token_id": getattr(tokenizer, "copy_token_id", None),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fd:
        for chunk in iter(lambda: fd.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_identity(path: str | Path, include_hash: bool = False) -> dict[str, Any]:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    identity = {
        "path": str(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if include_hash:
        identity["sha256"] = _sha256_file(resolved)
    return identity


def cache_manifest(
    *,
    tokenizer: PreTrainedTokenizer,
    stories_path: str,
    profiles_path: str,
    seed: int,
    record_count: int,
    profile_batch_size: int,
    build_command: str,
) -> dict[str, Any]:
    """Describe cache inputs and tokenization state for stale-cache detection."""
    return {
        "complete": True,
        "schema_version": CACHE_SCHEMA_VERSION,
        "algorithm": CACHE_ALGORITHM,
        "epoch": 0,
        "seed": int(seed),
        "copy_token_id": int(tokenizer.copy_token_id),
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "record_count": int(record_count),
        "profile_batch_size": int(profile_batch_size),
        "build_command": build_command,
        "sources": {
            "stories": source_identity(stories_path, include_hash=True),
            "profiles": source_identity(profiles_path, include_hash=True),
        },
    }


def _validate_uint32_tokens(record: dict[str, Any]) -> dict[str, Any]:
    for key in ("input_ids", "labels"):
        values = record[key]
        if any(
            not isinstance(value, int) or not 0 <= value <= UINT32_MAX
            for value in values
        ):
            raise ValueError(f"{key} contains a value outside uint32")
    if len(record["input_ids"]) != len(record["labels"]):
        raise ValueError("Cached input_ids and labels must have equal lengths")
    record["length"] = len(record["input_ids"])
    return record


def _iter_records(
    generator: SyntheticPIIGenerator,
    templates: list[str],
    profile_batch_size: int,
    workers: int,
) -> Iterable[dict[str, Any]]:
    def build(index_and_template: tuple[int, str]) -> dict[str, Any]:
        index, template = index_and_template
        return _validate_uint32_tokens(
            generator.build_aligned_pair(
                index=index,
                template=template,
                profile_batch_size=profile_batch_size,
            )
        )

    indexed_templates = list(enumerate(templates))
    if workers == 1:
        yield from tqdm(
            map(build, indexed_templates),
            total=len(indexed_templates),
            desc="Building ReGen cache",
        )
        return

    executor = ThreadPoolExecutor(max_workers=workers)
    pending = deque()
    template_iterator = iter(indexed_templates)
    try:
        for _ in range(min(len(indexed_templates), workers * 2)):
            pending.append(executor.submit(build, next(template_iterator)))

        with tqdm(total=len(indexed_templates), desc="Building ReGen cache") as progress:
            while pending:
                record = pending.popleft().result()
                progress.update()
                yield record
                try:
                    item = next(template_iterator)
                except StopIteration:
                    continue
                pending.append(executor.submit(build, item))
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _arrow_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("source_index", pa.uint32(), nullable=False),
            pa.field("input_profile_id", pa.string(), nullable=False),
            pa.field("label_profile_id", pa.string(), nullable=False),
            pa.field("length", pa.uint32(), nullable=False),
            pa.field("input_ids", pa.list_(pa.uint32()), nullable=False),
            pa.field("labels", pa.list_(pa.uint32()), nullable=False),
        ]
    )


def _write_arrow_records(
    path: Path,
    records: Iterable[dict[str, Any]],
    write_batch_size: int = DEFAULT_WRITE_BATCH_SIZE,
) -> int:
    schema = _arrow_schema()
    row_count = 0
    pending = []
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_stream(sink, schema) as writer:
            for record in records:
                pending.append(record)
                if len(pending) < write_batch_size:
                    continue
                writer.write_batch(pa.RecordBatch.from_pylist(pending, schema=schema))
                row_count += len(pending)
                pending.clear()
            if pending:
                writer.write_batch(pa.RecordBatch.from_pylist(pending, schema=schema))
                row_count += len(pending)
    return row_count


def _promote_cache(temp_path: Path, cache_path: Path, force: bool) -> None:
    if cache_path.exists() and not force:
        raise FileExistsError(
            f"Cache path already exists: {cache_path}. Pass --force to rebuild it."
        )

    backup_path = None
    if cache_path.exists():
        backup_path = cache_path.with_name(
            f".{cache_path.name}.backup-{uuid.uuid4().hex}"
        )
        os.replace(cache_path, backup_path)
    try:
        os.replace(temp_path, cache_path)
    except Exception:
        if backup_path is not None:
            os.replace(backup_path, cache_path)
        raise
    else:
        if backup_path is not None:
            shutil.rmtree(backup_path)


def build_cache(
    *,
    tokenizer: PreTrainedTokenizer,
    stories_path: str,
    profiles_path: str,
    cache_path: str,
    seed: int = 123,
    profile_batch_size: int = DEFAULT_PROFILE_BATCH_SIZE,
    workers: int = 1,
    force: bool = False,
    build_command: str = "python -m src.edit_regen.data.precompute_synthetic_pii",
) -> dict[str, Any]:
    """Build and atomically publish a complete Arrow cache."""
    if getattr(tokenizer, "copy_token_id", None) is None:
        raise ValueError("The preprocessing tokenizer must define copy_token_id")
    workers = int(workers)
    profile_batch_size = int(profile_batch_size)
    if workers <= 0:
        raise ValueError("workers must be positive")
    if profile_batch_size <= 0:
        raise ValueError("profile_batch_size must be positive")

    destination = Path(cache_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        raise FileExistsError(
            f"Cache path already exists: {destination}. Pass --force to rebuild it."
        )

    templates = load_story_templates(stories_path)
    generator = SyntheticPIIGenerator(
        tokenizer=tokenizer,
        profiles=load_synthetic_profiles(profiles_path),
        seed=seed,
        prepare_pair_index=True,
    )
    temp_path = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.building-", dir=destination.parent
        )
    )
    try:
        record_count = _write_arrow_records(
            temp_path / CACHE_DATA_FILENAME,
            _iter_records(
                generator=generator,
                templates=templates,
                profile_batch_size=profile_batch_size,
                workers=min(workers, max(1, len(templates))),
            ),
        )
        if record_count != len(templates):
            raise RuntimeError(
                f"Cache wrote {record_count} rows for {len(templates)} stories"
            )

        cached_dataset = _ArrowRows(temp_path / CACHE_DATA_FILENAME)
        if len(cached_dataset) != record_count:
            raise RuntimeError("Arrow cache row count changed after reopening")

        manifest = cache_manifest(
            tokenizer=tokenizer,
            stories_path=stories_path,
            profiles_path=profiles_path,
            seed=seed,
            record_count=record_count,
            profile_batch_size=profile_batch_size,
            build_command=build_command,
        )
        with (temp_path / CACHE_MANIFEST_FILENAME).open("w", encoding="utf-8") as fd:
            json.dump(manifest, fd, indent=2, sort_keys=True)
            fd.write("\n")
        _promote_cache(temp_path, destination, force=force)
        return manifest
    except BaseException:
        if temp_path.exists():
            shutil.rmtree(temp_path)
        raise


class CachedSyntheticPIITextDataset(TorchDataset):
    """Read precomputed ReGen inputs and labels from a memory-mapped Arrow file."""

    def __init__(
        self,
        args: DataArguments,
        tokenizer: PreTrainedTokenizer,
        cache_path: str,
        stories_path: str,
        profiles_path: str,
        seed: int = 123,
        num_samples: int | None = None,
        precompute_command: str = "bash bash_scripts/regen/precompute.bash",
        **kwargs,
    ) -> None:
        del args
        if tokenizer is None:
            raise ValueError("tokenizer is required for CachedSyntheticPIITextDataset")
        if getattr(tokenizer, "copy_token_id", None) is None:
            raise ValueError(
                "CachedSyntheticPIITextDataset requires a tokenizer with "
                "copy_token_id"
            )

        self.cache_path = Path(cache_path)
        self.precompute_command = precompute_command
        self._manifest = self._load_and_validate_manifest(
            tokenizer=tokenizer,
            stories_path=stories_path,
            profiles_path=profiles_path,
            seed=seed,
        )
        self._dataset = _ArrowRows(self.cache_path / CACHE_DATA_FILENAME)
        expected_columns = {
            "source_index",
            "input_profile_id",
            "label_profile_id",
            "length",
            "input_ids",
            "labels",
        }
        if set(self._dataset.column_names) != expected_columns:
            self._cache_error("cached Arrow columns do not match the expected schema")
        if len(self._dataset) != self._manifest["record_count"]:
            self._cache_error("cached Arrow row count does not match the manifest")

        if num_samples is not None and int(num_samples) < 0:
            raise ValueError("num_samples must be non-negative")
        available_samples = len(self._dataset)
        self._base_length = (
            available_samples
            if num_samples is None
            else min(int(num_samples), available_samples)
        )
        self._duplicates = max(1, int(kwargs.get("n_duplicates", 1) or 1))
        base_lengths = self._dataset.column_values(
            "length", stop=self._base_length
        )
        self._sequence_lengths = tuple(int(length) for length in base_lengths) * (
            self._duplicates
        )

    @property
    def sequence_lengths(self) -> tuple[int, ...]:
        """Return cached token counts in this dataset's index order."""
        return self._sequence_lengths

    def _cache_error(self, reason: str) -> None:
        raise RuntimeError(
            f"Synthetic PII cache at {self.cache_path} is unavailable or stale: "
            f"{reason}. Build it with:\n  {self.precompute_command}"
        )

    def _load_and_validate_manifest(
        self,
        *,
        tokenizer: PreTrainedTokenizer,
        stories_path: str,
        profiles_path: str,
        seed: int,
    ) -> Mapping[str, Any]:
        manifest_path = self.cache_path / CACHE_MANIFEST_FILENAME
        data_path = self.cache_path / CACHE_DATA_FILENAME
        if not manifest_path.is_file() or not data_path.is_file():
            self._cache_error("manifest.json or data.arrow is missing")

        try:
            with manifest_path.open("r", encoding="utf-8") as fd:
                manifest = json.load(fd)
        except (OSError, json.JSONDecodeError) as error:
            self._cache_error(f"manifest cannot be read ({error})")

        expected_values = {
            "complete": True,
            "schema_version": CACHE_SCHEMA_VERSION,
            "algorithm": CACHE_ALGORITHM,
            "epoch": 0,
            "seed": int(seed),
            "copy_token_id": int(tokenizer.copy_token_id),
            "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        }
        for key, expected in expected_values.items():
            if manifest.get(key) != expected:
                self._cache_error(
                    f"manifest {key}={manifest.get(key)!r}, expected {expected!r}"
                )

        for source_name, source_path in (
            ("stories", stories_path),
            ("profiles", profiles_path),
        ):
            expected_source = manifest.get("sources", {}).get(source_name, {})
            try:
                current_source = source_identity(source_path)
            except OSError as error:
                self._cache_error(f"{source_name} source cannot be read ({error})")
            for key in ("size", "mtime_ns"):
                if expected_source.get(key) != current_source[key]:
                    self._cache_error(
                        f"{source_name} source {key} changed since preprocessing"
                    )

        if not isinstance(manifest.get("record_count"), int):
            self._cache_error("manifest record_count is invalid")
        return manifest

    def set_epoch(self, epoch: int) -> None:
        """Validate epoch updates while intentionally reusing epoch-zero rows."""
        if int(epoch) < 0:
            raise ValueError("epoch must be non-negative")

    def __len__(self) -> int:
        return self._base_length * self._duplicates

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        row = self._dataset[index % self._base_length]
        return {
            "source_index": int(row["source_index"]),
            "user_id": row["input_profile_id"],
            "label_user_id": row["label_profile_id"],
            "input_ids": row["input_ids"],
            "labels": row["labels"],
        }
