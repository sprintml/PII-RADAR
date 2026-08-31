"""Joint ReGen-story and ModernBERT target-profile cache."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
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
    source_identity,
    tokenizer_fingerprint,
)
from ..contracts import (
    TARGET_PROFILE_FIELDS,
    TARGET_PROFILE_SERIALIZATION,
)
from ..pii_positions import normalize_pii_positions

from .cache import (
    CACHE_DATA_FILENAME,
    CACHE_MANIFEST_FILENAME,
    CACHE_SCHEMA_VERSION,
)
from .generator import SyntheticPIITrainingDataset
from .profiles import load_synthetic_profiles, normalized_profile_values


CONDITIONED_CACHE_SCHEMA_VERSION = 2
CONDITIONED_CACHE_ALGORITHM = "profile-conditioned-regen-v1"
CONDITIONED_CACHE_DATA_FILENAME = "data.arrow"


def target_profile_values(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the exact profile values exposed to ReGen story templates."""
    return normalized_profile_values(profile)


def format_target_profile(profile: Mapping[str, Any]) -> str:
    """Serialize a target profile in stable key-value order."""
    values = target_profile_values(profile)
    parts = [
        f"{key}: {values[key]}"
        for key in TARGET_PROFILE_FIELDS
        if values.get(key) not in (None, "")
    ]
    if not parts:
        raise ValueError("Target profile has no replacement attributes")
    return "; ".join(parts)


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
            pa.field("encoder_length", pa.uint32(), nullable=False),
            pa.field("encoder_input_ids", pa.list_(pa.uint32()), nullable=False),
        ]
    )


def _promote_cache(temporary: Path, destination: Path, force: bool) -> None:
    promote_cache_directory(
        temporary,
        destination,
        force=force,
        exists_message=f"Conditioned cache already exists: {destination}",
    )


def build_profile_conditioned_cache(
    *,
    source_cache_path: str | Path,
    cache_path: str | Path,
    profiles_path: str | Path,
    qwen_tokenizer: PreTrainedTokenizerBase,
    encoder_tokenizer: PreTrainedTokenizerBase,
    tokenizer_batch_size: int = 512,
    force: bool = False,
    build_command: str = (
        "python -m src.edit_regen.data.commands.precompute_profile_conditioned_synthetic"
    ),
) -> dict[str, Any]:
    """Augment an existing aligned ReGen cache with target-profile tokens."""
    tokenizer_batch_size = int(tokenizer_batch_size)
    if tokenizer_batch_size <= 0:
        raise ValueError("tokenizer_batch_size must be positive")
    if encoder_tokenizer.cls_token_id is None or encoder_tokenizer.sep_token_id is None:
        raise ValueError("ModernBERT tokenizer must define CLS and SEP tokens")
    source_root = Path(source_cache_path).resolve()
    source_manifest_path = source_root / CACHE_MANIFEST_FILENAME
    try:
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read source ReGen cache: {error}") from error
    if source_manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise RuntimeError(
            "Source ReGen cache has a stale schema; rebuild it before creating "
            "the conditioned cache"
        )
    if source_manifest.get("tokenizer_fingerprint") != tokenizer_fingerprint(
        qwen_tokenizer
    ):
        raise RuntimeError("Source ReGen cache has a stale Qwen tokenizer")
    source_rows = _ArrowRows(source_root / CACHE_DATA_FILENAME)
    profiles = load_synthetic_profiles(profiles_path)
    target_ids = source_rows.column_values("label_profile_id")
    missing = sorted(set(target_ids) - set(profiles))
    if missing:
        raise ValueError(f"Target profile IDs are missing from profiles JSON: {missing[:5]}")

    encoded: dict[str, list[int]] = {}
    unique_ids = sorted(set(target_ids))
    for start in range(0, len(unique_ids), tokenizer_batch_size):
        batch_ids = unique_ids[start : start + tokenizer_batch_size]
        texts = [format_target_profile(profiles[profile_id]) for profile_id in batch_ids]
        tokenized = encoder_tokenizer(
            texts,
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )["input_ids"]
        for profile_id, values in zip(batch_ids, tokenized, strict=True):
            values = [int(value) for value in values]
            if (
                not values
                or values[0] != encoder_tokenizer.cls_token_id
                or values[-1] != encoder_tokenizer.sep_token_id
            ):
                raise RuntimeError("ModernBERT special-token framing changed")
            encoded[profile_id] = values

    destination = Path(cache_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        raise FileExistsError(f"Conditioned cache already exists: {destination}")
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.building-", dir=destination.parent)
    )
    try:
        data_path = temporary / CONDITIONED_CACHE_DATA_FILENAME
        count = 0
        with pa.OSFile(str(data_path), "wb") as sink:
            with pa.ipc.new_stream(sink, _arrow_schema()) as writer:
                pending = []
                for index in range(len(source_rows)):
                    row = source_rows[index]
                    encoder_ids = encoded[str(row["label_profile_id"])]
                    pending.append(
                        {
                            **row,
                            "encoder_length": len(encoder_ids),
                            "encoder_input_ids": encoder_ids,
                        }
                    )
                    if len(pending) >= 512:
                        writer.write_batch(
                            pa.RecordBatch.from_pylist(pending, schema=_arrow_schema())
                        )
                        count += len(pending)
                        pending.clear()
                if pending:
                    writer.write_batch(
                        pa.RecordBatch.from_pylist(pending, schema=_arrow_schema())
                    )
                    count += len(pending)
        manifest = {
            "complete": True,
            "schema_version": CONDITIONED_CACHE_SCHEMA_VERSION,
            "algorithm": CONDITIONED_CACHE_ALGORITHM,
            "build_command": build_command,
            "record_count": count,
            "target_profile_serialization": TARGET_PROFILE_SERIALIZATION,
            "target_profile_fields": list(TARGET_PROFILE_FIELDS),
            "qwen_tokenizer_fingerprint": tokenizer_fingerprint(qwen_tokenizer),
            "encoder_tokenizer_fingerprint": tokenizer_fingerprint(encoder_tokenizer),
            "sources": {
                "source_manifest": source_identity(source_manifest_path, include_hash=True),
                "source_data": source_identity(
                    source_root / CACHE_DATA_FILENAME, include_hash=True
                ),
                "profiles": source_identity(profiles_path, include_hash=True),
            },
        }
        with (temporary / CACHE_MANIFEST_FILENAME).open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
        _promote_cache(temporary, destination, force)
        return manifest
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


class CachedProfileConditionedSyntheticDataset(TorchDataset):
    """Read stories, labels, and target-profile encoder inputs from Arrow."""

    def __init__(
        self,
        args: DataArguments,
        cache_path: str,
        qwen_tokenizer: PreTrainedTokenizerBase | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        encoder_tokenizer: PreTrainedTokenizerBase | None = None,
        source_cache_path: str | None = None,
        profiles_path: str | None = None,
        num_samples: int | None = None,
        precompute_command: str = (
            "python -m src.edit_regen.data.commands.precompute_profile_conditioned_synthetic"
        ),
        **kwargs,
    ) -> None:
        del args
        qwen_tokenizer = tokenizer if qwen_tokenizer is None else qwen_tokenizer
        if qwen_tokenizer is None or encoder_tokenizer is None:
            raise ValueError("Both Qwen and encoder tokenizers are required")
        self.cache_path = Path(cache_path)
        self.precompute_command = precompute_command
        self.manifest = read_cache_manifest(
            self.cache_path, fail=self._cache_error
        )
        expected = {
            "complete": True,
            "schema_version": CONDITIONED_CACHE_SCHEMA_VERSION,
            "algorithm": CONDITIONED_CACHE_ALGORITHM,
            "target_profile_serialization": TARGET_PROFILE_SERIALIZATION,
            "target_profile_fields": list(TARGET_PROFILE_FIELDS),
            "qwen_tokenizer_fingerprint": tokenizer_fingerprint(qwen_tokenizer),
            "encoder_tokenizer_fingerprint": tokenizer_fingerprint(encoder_tokenizer),
        }
        require_manifest_values(
            self.manifest, expected, fail=self._cache_error
        )
        if (source_cache_path is None) != (profiles_path is None):
            raise ValueError(
                "source_cache_path and profiles_path must be provided together"
            )
        if source_cache_path is not None:
            current_sources = {
                "source_manifest": Path(source_cache_path) / CACHE_MANIFEST_FILENAME,
                "source_data": Path(source_cache_path) / CACHE_DATA_FILENAME,
                "profiles": Path(profiles_path),
            }
            for source_name, source_path in current_sources.items():
                try:
                    current = source_identity(source_path)
                except OSError as error:
                    self._cache_error(f"{source_name} cannot be read ({error})")
                stored = self.manifest.get("sources", {}).get(source_name, {})
                for identity_key in ("size", "mtime_ns"):
                    if stored.get(identity_key) != current[identity_key]:
                        self._cache_error(f"{source_name} {identity_key} changed")
        self._rows = open_arrow_cache(
            self.cache_path / CONDITIONED_CACHE_DATA_FILENAME,
            schema=_arrow_schema(),
            expected_rows=self.manifest.get("record_count"),
            fail=self._cache_error,
            rows_class=_ArrowRows,
        )
        self._index = DatasetIndex.create(
            len(self._rows),
            num_samples=num_samples,
            n_duplicates=kwargs.get("n_duplicates"),
        )
        lengths = self._rows.column_values("length", stop=self._index.base_length)
        self._sequence_lengths = self._index.repeat(
            [int(value) for value in lengths]
        )

    def _cache_error(self, reason: str) -> None:
        raise RuntimeError(
            f"Conditioned ReGen cache at {self.cache_path} is unavailable or stale: "
            f"{reason}. Build it with:\n  {self.precompute_command}"
        )

    @property
    def sequence_lengths(self) -> tuple[int, ...]:
        return self._sequence_lengths

    def set_epoch(self, epoch: int) -> None:
        if int(epoch) < 0:
            raise ValueError("epoch must be non-negative")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._rows[self._index.resolve(index)]
        return {
            "source_index": int(row["source_index"]),
            "user_id": str(row["input_profile_id"]),
            "label_user_id": str(row["label_profile_id"]),
            "input_ids": list(row["input_ids"]),
            "labels": list(row["labels"]),
            "pii_positions": normalize_pii_positions(row["pii_positions"]),
            "encoder_input_ids": list(row["encoder_input_ids"]),
            "encoder_attention_mask": [1] * int(row["encoder_length"]),
        }


class ProfileConditionedSyntheticEvaluationDataset(SyntheticPIITrainingDataset):
    """Fresh alternative-profile pairs with on-demand ModernBERT tokenization."""

    def __init__(self, *args, encoder_tokenizer=None, **kwargs) -> None:
        if encoder_tokenizer is None:
            raise ValueError("Conditioned evaluation requires encoder_tokenizer")
        self.encoder_tokenizer = encoder_tokenizer
        super().__init__(*args, **kwargs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = super().__getitem__(index)
        profile_id = str(sample["label_user_id"])
        profile = self.generator.profiles[profile_id]
        encoder_ids = self.encoder_tokenizer(
            format_target_profile(profile),
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )["input_ids"]
        return {
            **sample,
            "encoder_input_ids": list(encoder_ids),
            "encoder_attention_mask": [1] * len(encoder_ids),
        }
