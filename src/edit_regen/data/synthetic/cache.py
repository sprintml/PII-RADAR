"""Build, validate, and read memory-mapped synthetic PII token caches."""

from __future__ import annotations

import json
import shutil
import tempfile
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

from ..cache_utils import (
    ArrowRows as _ArrowRows,
    DatasetIndex,
    open_arrow_cache,
    promote_cache_directory,
    read_cache_manifest,
    require_manifest_values,
    sha256_file as _sha256_file,
    source_identity,
    tokenizer_fingerprint,
)
from ..pii_positions import normalize_pii_positions
from .generator import (
    SyntheticPIIGenerator,
    load_story_templates,
    load_synthetic_profiles,
)


CACHE_SCHEMA_VERSION = 4
CACHE_ALGORITHM = "token-signature-disjoint-multi-pair-v3"
PAIRING_POLICY = "seeded-shuffle-disjoint-drop-odd-v1"
CACHE_DATA_FILENAME = "data.arrow"
CACHE_MANIFEST_FILENAME = "manifest.json"
DEFAULT_PROFILE_BATCH_SIZE = 64
DEFAULT_WRITE_BATCH_SIZE = 128
UINT32_MAX = 2**32 - 1


def cache_manifest(
    *,
    tokenizer: PreTrainedTokenizer,
    stories_path: str,
    profiles_path: str,
    seed: int,
    story_count: int,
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
        "story_count": int(story_count),
        "record_count": int(record_count),
        "pairing_policy": PAIRING_POLICY,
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
    positions = normalize_pii_positions(record.get("pii_positions"))
    if any(
        position < 0 or position >= len(record["input_ids"])
        for type_positions in positions.values()
        for position in type_positions
    ):
        raise ValueError("pii_positions contains an out-of-bounds token position")
    record["pii_positions"] = positions
    record["length"] = len(record["input_ids"])
    return record


def _iter_records(
    generator: SyntheticPIIGenerator,
    templates: list[str],
    profile_batch_size: int,
    workers: int,
) -> Iterable[dict[str, Any]]:
    def build(index_and_template: tuple[int, str]) -> list[dict[str, Any]]:
        index, template = index_and_template
        return [
            _validate_uint32_tokens(record)
            for record in generator.build_aligned_pairs(
                index=index,
                template=template,
                profile_batch_size=profile_batch_size,
            )
        ]

    indexed_templates = list(enumerate(templates))
    if workers == 1:
        for records in tqdm(
            map(build, indexed_templates),
            total=len(indexed_templates),
            desc="Building ReGen cache",
        ):
            yield from records
        return

    executor = ThreadPoolExecutor(max_workers=workers)
    pending = deque()
    template_iterator = iter(indexed_templates)
    try:
        for _ in range(min(len(indexed_templates), workers * 2)):
            pending.append(executor.submit(build, next(template_iterator)))

        with tqdm(total=len(indexed_templates), desc="Building ReGen cache") as progress:
            while pending:
                records = pending.popleft().result()
                progress.update()
                yield from records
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
            pa.field(
                "pii_positions",
                pa.map_(pa.string(), pa.list_(pa.uint32())),
                nullable=False,
            ),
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
    promote_cache_directory(temp_path, cache_path, force=force)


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
    build_command: str = "python -m src.edit_regen.data.commands.precompute_synthetic_pii",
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
        if record_count < len(templates):
            raise RuntimeError(
                f"Cache wrote only {record_count} rows for {len(templates)} stories"
            )

        cached_dataset = _ArrowRows(temp_path / CACHE_DATA_FILENAME)
        if len(cached_dataset) != record_count:
            raise RuntimeError("Arrow cache row count changed after reopening")

        manifest = cache_manifest(
            tokenizer=tokenizer,
            stories_path=stories_path,
            profiles_path=profiles_path,
            seed=seed,
            story_count=len(templates),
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
        self._dataset = open_arrow_cache(
            self.cache_path / CACHE_DATA_FILENAME,
            schema=_arrow_schema(),
            expected_rows=self._manifest["record_count"],
            fail=self._cache_error,
            rows_class=_ArrowRows,
        )

        self._index = DatasetIndex.create(
            len(self._dataset),
            num_samples=num_samples,
            n_duplicates=kwargs.get("n_duplicates"),
        )
        base_lengths = self._dataset.column_values(
            "length", stop=self._index.base_length
        )
        self._sequence_lengths = self._index.repeat(
            [int(length) for length in base_lengths]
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
        manifest = read_cache_manifest(self.cache_path, fail=self._cache_error)

        expected_values = {
            "complete": True,
            "schema_version": CACHE_SCHEMA_VERSION,
            "algorithm": CACHE_ALGORITHM,
            "epoch": 0,
            "seed": int(seed),
            "copy_token_id": int(tokenizer.copy_token_id),
            "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
            "pairing_policy": PAIRING_POLICY,
        }
        require_manifest_values(
            manifest, expected_values, fail=self._cache_error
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

        for count_name in ("story_count", "record_count"):
            count = manifest.get(count_name)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                self._cache_error(f"manifest {count_name} is invalid")
        if manifest["record_count"] < manifest["story_count"]:
            self._cache_error("manifest has fewer records than stories")
        return manifest

    def set_epoch(self, epoch: int) -> None:
        """Validate epoch updates while intentionally reusing epoch-zero rows."""
        if int(epoch) < 0:
            raise ValueError("epoch must be non-negative")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._dataset[self._index.resolve(index)]
        return {
            "source_index": int(row["source_index"]),
            "user_id": row["input_profile_id"],
            "label_user_id": row["label_profile_id"],
            "input_ids": row["input_ids"],
            "labels": row["labels"],
            "pii_positions": normalize_pii_positions(row["pii_positions"]),
        }
