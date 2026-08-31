"""Precompute and read tokenized Privasis-Zero profile caches."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
from datasets import Dataset, load_dataset
from torch.utils.data import Dataset as TorchDataset
from transformers import PreTrainedTokenizerBase

from src.edit_regen.config import DataArguments

from ..cache_utils import (
    ArrowRows as _ArrowRows,
    DatasetIndex,
    open_arrow_cache,
    promote_cache_directory,
    read_cache_manifest,
    require_manifest_values,
    tokenizer_fingerprint,
)
from ..contracts import (
    PROFILE_KEYS,
    PROFILE_NO_FIELD_ID,
    PROFILE_SERIALIZATION,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
)

DATASET_NAME = "nvidia/Privasis-Zero"
DATASET_CONFIG = "corpus"
SOURCE_SPLIT = "train"
TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validation"
SPLITS = (TRAIN_SPLIT, VALIDATION_SPLIT)

CACHE_SCHEMA_VERSION = 2
CACHE_ALGORITHM = "privasis-profile-inputs-v2"
CACHE_MANIFEST_FILENAME = "manifest.json"
CACHE_DATA_FILENAMES = {
    TRAIN_SPLIT: "train.arrow",
    VALIDATION_SPLIT: "validation.arrow",
}
DEFAULT_SPLIT_SEED = 123
DEFAULT_VALIDATION_FRACTION = 0.1
DEFAULT_MAP_BATCH_SIZE = 512
DEFAULT_WRITE_BATCH_SIZE = 512
UINT32_MAX = 2**32 - 1


def _profile_mapping(profile: str | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(profile, str):
        try:
            payload = json.loads(profile)
        except json.JSONDecodeError as error:
            raise ValueError("profile is not valid JSON") from error
    elif isinstance(profile, Mapping):
        payload = profile
    else:
        raise ValueError("profile must be a JSON string or mapping")

    nested = payload.get("profile")
    if nested is not None:
        payload = nested
    if not isinstance(payload, Mapping):
        raise ValueError("profile payload must contain a profile mapping")
    return payload


def format_profile(profile: str | Mapping[str, Any]) -> str:
    """Render allowed profile fields in one canonical, stable order."""
    text, _ = _render_profile(profile)
    return text


def _render_profile(
    profile: str | Mapping[str, Any],
) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Render a profile and return character spans for keys and values."""
    values = _profile_mapping(profile)
    parts: list[str] = []
    spans: list[tuple[int, int, int, int]] = []
    cursor = 0
    for field_id, key in enumerate(PROFILE_KEYS):
        value = values.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, (Mapping, list, tuple, set)):
            raise ValueError(f"profile field {key!r} must be scalar")
        if parts:
            parts.append("; ")
            cursor += 2
        parts.append(key)
        spans.append(
            (cursor, cursor + len(key), PROFILE_TOKEN_ROLE_KEY, field_id)
        )
        cursor += len(key)
        parts.append(": ")
        cursor += 2
        rendered_value = str(value)
        parts.append(rendered_value)
        spans.append(
            (
                cursor,
                cursor + len(rendered_value),
                PROFILE_TOKEN_ROLE_VALUE,
                field_id,
            )
        )
        cursor += len(rendered_value)
    if not parts:
        raise ValueError("profile contains no non-empty allowed fields")
    return "".join(parts), spans


def _arrow_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("source_index", pa.uint32(), nullable=False),
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("length", pa.uint32(), nullable=False),
            pa.field("input_ids", pa.list_(pa.uint32()), nullable=False),
            pa.field("profile_token_roles", pa.list_(pa.uint8()), nullable=False),
            pa.field("profile_field_ids", pa.list_(pa.int8()), nullable=False),
        ]
    )


def _tokenize_profile_batch(
    batch: Mapping[str, list[Any]],
    *,
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, list[Any]]:
    texts = []
    character_spans = []
    source_indices = batch["_source_index"]
    for source_index, profile in zip(source_indices, batch["profile"]):
        try:
            text, spans = _render_profile(profile)
            texts.append(text)
            character_spans.append(spans)
        except ValueError as error:
            raise ValueError(
                f"Invalid Privasis profile at source row {source_index}: {error}"
            ) from error

    tokenized = tokenizer(
        texts,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    eos_token_id = tokenizer.eos_token_id
    input_ids = []
    profile_token_roles = []
    profile_field_ids = []
    for source_index, values, offsets, spans in zip(
        source_indices,
        tokenized["input_ids"],
        tokenized["offset_mapping"],
        character_spans,
        strict=True,
    ):
        values = [int(value) for value in values]
        if len(values) != len(offsets):
            raise ValueError(
                f"Profile at source row {source_index} has misaligned token offsets"
            )
        roles = []
        field_ids = []
        for token_start, token_end in offsets:
            matches = {
                (role, field_id)
                for span_start, span_end, role, field_id in spans
                if max(int(token_start), span_start) < min(int(token_end), span_end)
            }
            if len(matches) > 1:
                raise ValueError(
                    f"Profile at source row {source_index} has a token spanning "
                    "multiple profile fields"
                )
            if matches:
                role, field_id = matches.pop()
            else:
                role, field_id = PROFILE_TOKEN_ROLE_OTHER, PROFILE_NO_FIELD_ID
            roles.append(role)
            field_ids.append(field_id)
        if eos_token_id is not None:
            values.append(int(eos_token_id))
            roles.append(PROFILE_TOKEN_ROLE_OTHER)
            field_ids.append(PROFILE_NO_FIELD_ID)
        if not values:
            raise ValueError(
                f"Profile at source row {source_index} tokenized to an empty sequence"
            )
        if any(value < 0 or value > UINT32_MAX for value in values):
            raise ValueError(
                f"Profile at source row {source_index} has a token outside uint32"
            )
        input_ids.append(values)
        profile_token_roles.append(roles)
        profile_field_ids.append(field_ids)

    return {
        "source_index": [int(index) for index in source_indices],
        "source_id": [str(value) for value in batch["id"]],
        "length": [len(values) for values in input_ids],
        "input_ids": input_ids,
        "profile_token_roles": profile_token_roles,
        "profile_field_ids": profile_field_ids,
    }


def _write_arrow_dataset(
    path: Path,
    dataset: Dataset,
    write_batch_size: int = DEFAULT_WRITE_BATCH_SIZE,
) -> int:
    schema = _arrow_schema()
    row_count = 0
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_stream(sink, schema) as writer:
            for batch in dataset.iter(batch_size=write_batch_size):
                records = [
                    {
                        key: batch[key][index]
                        for key in schema.names
                    }
                    for index in range(len(batch["source_index"]))
                ]
                writer.write_batch(pa.RecordBatch.from_pylist(records, schema=schema))
                row_count += len(records)
    return row_count


def _promote_cache(temp_path: Path, cache_path: Path, force: bool) -> None:
    promote_cache_directory(temp_path, cache_path, force=force)


def _map_profiles(
    dataset: Dataset,
    *,
    tokenizer: PreTrainedTokenizerBase,
    workers: int,
    map_batch_size: int,
) -> Dataset:
    map_kwargs = {}
    if workers > 1:
        map_kwargs["num_proc"] = workers
    return dataset.map(
        _tokenize_profile_batch,
        batched=True,
        batch_size=map_batch_size,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset.column_names,
        desc="Tokenizing Privasis profiles",
        **map_kwargs,
    )


def build_privasis_profile_cache(
    *,
    tokenizer: PreTrainedTokenizerBase,
    cache_path: str,
    split_seed: int = DEFAULT_SPLIT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    workers: int = 1,
    map_batch_size: int = DEFAULT_MAP_BATCH_SIZE,
    force: bool = False,
    build_command: str = (
        "python -m src.edit_regen.data.commands.precompute_privasis_profiles"
    ),
) -> dict[str, Any]:
    """Build and atomically publish train/validation profile token caches."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "Profile cache preprocessing requires a fast tokenizer for offsets"
        )
    workers = int(workers)
    map_batch_size = int(map_batch_size)
    validation_fraction = float(validation_fraction)
    if workers <= 0:
        raise ValueError("workers must be positive")
    if map_batch_size <= 0:
        raise ValueError("map_batch_size must be positive")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")

    destination = Path(cache_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        raise FileExistsError(
            f"Cache path already exists: {destination}. Pass --force to rebuild it."
        )

    source = load_dataset(DATASET_NAME, DATASET_CONFIG, split=SOURCE_SPLIT)
    source = source.select_columns(["id", "profile"])
    source_count = len(source)
    source_fingerprint = getattr(source, "_fingerprint", None)
    source = source.add_column("_source_index", range(source_count))
    split_datasets = source.train_test_split(
        test_size=validation_fraction,
        seed=int(split_seed),
        shuffle=True,
    )
    raw_splits = {
        TRAIN_SPLIT: split_datasets["train"],
        VALIDATION_SPLIT: split_datasets["test"],
    }

    temp_path = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.building-", dir=destination.parent
        )
    )
    try:
        split_metadata = {}
        for split_name in SPLITS:
            mapped = _map_profiles(
                raw_splits[split_name],
                tokenizer=tokenizer,
                workers=workers,
                map_batch_size=map_batch_size,
            )
            data_path = temp_path / CACHE_DATA_FILENAMES[split_name]
            record_count = _write_arrow_dataset(data_path, mapped)
            if record_count != len(raw_splits[split_name]):
                raise RuntimeError(
                    f"Cache wrote {record_count} rows for "
                    f"{len(raw_splits[split_name])} "
                    f"{split_name} profiles"
                )
            if len(_ArrowRows(data_path)) != record_count:
                raise RuntimeError(
                    f"{split_name} Arrow row count changed after reopening"
                )
            split_metadata[split_name] = {
                "filename": CACHE_DATA_FILENAMES[split_name],
                "record_count": record_count,
            }

        cached_count = sum(
            item["record_count"] for item in split_metadata.values()
        )
        if cached_count != source_count:
            raise RuntimeError("Cached split counts do not cover the source dataset")

        manifest = {
            "complete": True,
            "schema_version": CACHE_SCHEMA_VERSION,
            "algorithm": CACHE_ALGORITHM,
            "build_command": build_command,
            "dataset": {
                "name": DATASET_NAME,
                "config": DATASET_CONFIG,
                "source_split": SOURCE_SPLIT,
                "fingerprint": source_fingerprint,
                "record_count": source_count,
            },
            "split_seed": int(split_seed),
            "validation_fraction": validation_fraction,
            "profile_keys": list(PROFILE_KEYS),
            "profile_serialization": PROFILE_SERIALIZATION,
            "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
            "splits": split_metadata,
        }
        with (temp_path / CACHE_MANIFEST_FILENAME).open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
        _promote_cache(temp_path, destination, force=force)
        return manifest
    except BaseException:
        if temp_path.exists():
            shutil.rmtree(temp_path)
        raise


class CachedPrivasisProfileDataset(TorchDataset):
    """Read one split of a precomputed Privasis profile cache."""

    def __init__(
        self,
        args: DataArguments,
        cache_path: str,
        split: str,
        tokenizer: PreTrainedTokenizerBase | None = None,
        num_samples: int | None = None,
        precompute_command: str = (
            "bash bash_scripts/regen/precompute_privasis_profiles.bash "
            "precompute_profiles.force=true"
        ),
        **kwargs,
    ) -> None:
        del args
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}; got {split!r}")
        self.cache_path = Path(cache_path)
        self.split = split
        self.precompute_command = precompute_command
        self._manifest = self._load_and_validate_manifest(tokenizer=tokenizer)
        split_manifest = self._manifest["splits"][split]
        self._dataset = open_arrow_cache(
            self.cache_path / split_manifest["filename"],
            schema=_arrow_schema(),
            expected_rows=split_manifest["record_count"],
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
        return self._sequence_lengths

    def _cache_error(self, reason: str) -> None:
        raise RuntimeError(
            f"Privasis profile cache at {self.cache_path} is unavailable or stale: "
            f"{reason}. Build it with:\n  {self.precompute_command}"
        )

    def _load_and_validate_manifest(
        self,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> Mapping[str, Any]:
        manifest = read_cache_manifest(self.cache_path, fail=self._cache_error)

        expected = {
            "complete": True,
            "schema_version": CACHE_SCHEMA_VERSION,
            "algorithm": CACHE_ALGORITHM,
            "profile_keys": list(PROFILE_KEYS),
            "profile_serialization": PROFILE_SERIALIZATION,
        }
        require_manifest_values(manifest, expected, fail=self._cache_error)
        dataset_manifest = manifest.get("dataset")
        expected_dataset = {
            "name": DATASET_NAME,
            "config": DATASET_CONFIG,
            "source_split": SOURCE_SPLIT,
        }
        if not isinstance(dataset_manifest, Mapping) or any(
            dataset_manifest.get(key) != value
            for key, value in expected_dataset.items()
        ):
            self._cache_error("manifest dataset identity is invalid")
        if tokenizer is not None:
            tokenizer_size = len(tokenizer)
            if tokenizer_size <= 0:
                self._cache_error("tokenizer vocabulary is empty")
            current_fingerprint = tokenizer_fingerprint(tokenizer)
            if manifest.get("tokenizer_fingerprint") != current_fingerprint:
                self._cache_error(
                    "manifest tokenizer fingerprint does not match the "
                    "active tokenizer"
                )
        splits = manifest.get("splits")
        if not isinstance(splits, Mapping):
            self._cache_error("manifest splits are invalid")
        split_manifest = splits.get(self.split)
        if not isinstance(split_manifest, Mapping):
            self._cache_error(f"manifest has no {self.split!r} split")
        record_count = split_manifest.get("record_count")
        if not isinstance(record_count, int) or record_count < 0:
            self._cache_error(f"manifest {self.split!r} record_count is invalid")
        filename = split_manifest.get("filename")
        if filename != CACHE_DATA_FILENAMES[self.split]:
            self._cache_error(f"manifest {self.split!r} filename is invalid")
        if not (self.cache_path / filename).is_file():
            self._cache_error(f"{filename} is missing")
        return manifest

    def set_epoch(self, epoch: int) -> None:
        if int(epoch) < 0:
            raise ValueError("epoch must be non-negative")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._dataset[self._index.resolve(index)]
        return {
            "source_index": int(row["source_index"]),
            "source_id": row["source_id"],
            "input_ids": row["input_ids"],
            "profile_token_roles": row["profile_token_roles"],
            "profile_field_ids": row["profile_field_ids"],
        }
