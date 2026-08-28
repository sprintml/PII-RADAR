"""Versioned paired ModernBERT-input/Qwen-target profile cache."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
from torch.utils.data import Dataset as TorchDataset
from transformers import PreTrainedTokenizerBase

from src.edit_regen.config.arguments import (
    MODERNBERT_REPOSITORY,
    MODERNBERT_REVISION,
)

from .privasis_profiles import (
    CACHE_MANIFEST_FILENAME,
    PROFILE_KEYS,
    PROFILE_SERIALIZATION,
    SPLITS,
    _ArrowRows,
)
from .synthetic_pii_cache import tokenizer_fingerprint


PAIRED_CACHE_SCHEMA_VERSION = 1
PAIRED_CACHE_ALGORITHM = "privasis-profile-modernbert-qwen-pairs-v1"
PAIRED_CACHE_DATA_FILENAMES = {
    "train": "train.arrow",
    "validation": "validation.arrow",
}
QWEN_REPOSITORY = "Qwen/Qwen3-0.6B"
QWEN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sequence_sha256(values: list[Any]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(_canonical_json(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _paired_arrow_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("source_index", pa.uint32(), nullable=False),
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("qwen_length", pa.uint32(), nullable=False),
            pa.field("input_ids", pa.list_(pa.uint32()), nullable=False),
            pa.field("profile_token_roles", pa.list_(pa.uint8()), nullable=False),
            pa.field("profile_field_ids", pa.list_(pa.int8()), nullable=False),
            pa.field("encoder_length", pa.uint32(), nullable=False),
            pa.field("encoder_input_ids", pa.list_(pa.uint32()), nullable=False),
        ]
    )


def _promote_cache(temp_path: Path, cache_path: Path, force: bool) -> None:
    if cache_path.exists() and not force:
        raise FileExistsError(
            f"Paired cache already exists: {cache_path}. Pass --force to rebuild it."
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


def _validate_tokenizers(
    qwen_tokenizer: PreTrainedTokenizerBase,
    encoder_tokenizer: PreTrainedTokenizerBase,
) -> None:
    if not getattr(qwen_tokenizer, "is_fast", False):
        raise ValueError("The Qwen tokenizer must be fast")
    if not getattr(encoder_tokenizer, "is_fast", False):
        raise ValueError("The ModernBERT tokenizer must be fast")
    if encoder_tokenizer.cls_token_id is None or encoder_tokenizer.sep_token_id is None:
        raise ValueError("ModernBERT tokenizer must define CLS and SEP")
    if encoder_tokenizer.pad_token_id is None:
        raise ValueError("ModernBERT tokenizer must define PAD")


def build_paired_profile_cache(
    *,
    qwen_cache_path: str | Path,
    cache_path: str | Path,
    qwen_tokenizer: PreTrainedTokenizerBase,
    encoder_tokenizer: PreTrainedTokenizerBase,
    qwen_repository: str = QWEN_REPOSITORY,
    qwen_revision: str = QWEN_REVISION,
    encoder_repository: str = MODERNBERT_REPOSITORY,
    encoder_revision: str = MODERNBERT_REVISION,
    tokenizer_batch_size: int = 512,
    max_records_per_split: int | None = None,
    force: bool = False,
    build_command: str = "python -m src.edit_regen.data.precompute_privasis_profile_pairs",
) -> dict[str, Any]:
    """Build a separate cache by losslessly decoding the existing Qwen cache."""
    _validate_tokenizers(qwen_tokenizer, encoder_tokenizer)
    if qwen_repository != QWEN_REPOSITORY or qwen_revision != QWEN_REVISION:
        raise ValueError("Qwen identity differs from the pinned campaign snapshot")
    if (
        encoder_repository != MODERNBERT_REPOSITORY
        or encoder_revision != MODERNBERT_REVISION
    ):
        raise ValueError("ModernBERT identity differs from the pinned campaign snapshot")
    tokenizer_batch_size = int(tokenizer_batch_size)
    if tokenizer_batch_size <= 0:
        raise ValueError("tokenizer_batch_size must be positive")
    if max_records_per_split is not None and int(max_records_per_split) <= 0:
        raise ValueError("max_records_per_split must be positive when provided")

    source_root = Path(qwen_cache_path).resolve()
    try:
        source_manifest = json.loads(
            (source_root / CACHE_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read source Qwen cache: {error}") from error
    if source_manifest.get("profile_serialization") != PROFILE_SERIALIZATION:
        raise RuntimeError("Source Qwen cache serialization is incompatible")
    if source_manifest.get("profile_keys") != list(PROFILE_KEYS):
        raise RuntimeError("Source Qwen cache field order is incompatible")
    expected_qwen_fingerprint = tokenizer_fingerprint(qwen_tokenizer)
    if source_manifest.get("tokenizer_fingerprint") != expected_qwen_fingerprint:
        raise RuntimeError("Source Qwen cache tokenizer fingerprint is stale")

    destination = Path(cache_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        raise FileExistsError(
            f"Paired cache already exists: {destination}. Pass --force to rebuild it."
        )
    temp_path = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.building-", dir=destination.parent
        )
    )
    try:
        split_metadata: dict[str, dict[str, Any]] = {}
        for split in SPLITS:
            source_split = source_manifest["splits"][split]
            source_rows = _ArrowRows(source_root / source_split["filename"])
            selected_count = len(source_rows)
            if max_records_per_split is not None:
                selected_count = min(selected_count, int(max_records_per_split))
            data_path = temp_path / PAIRED_CACHE_DATA_FILENAMES[split]
            source_ids: list[str] = []
            source_indices: list[int] = []
            written = 0
            with pa.OSFile(str(data_path), "wb") as sink:
                with pa.ipc.new_stream(sink, _paired_arrow_schema()) as writer:
                    for start in range(0, selected_count, tokenizer_batch_size):
                        stop = min(start + tokenizer_batch_size, selected_count)
                        rows = [source_rows[index] for index in range(start, stop)]
                        qwen_values = [list(row["input_ids"]) for row in rows]
                        if qwen_tokenizer.eos_token_id is not None and any(
                            not values or values[-1] != qwen_tokenizer.eos_token_id
                            for values in qwen_values
                        ):
                            raise RuntimeError("Qwen cache row is missing its terminal EOS")
                        texts = qwen_tokenizer.batch_decode(
                            [values[:-1] for values in qwen_values],
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        )
                        modern = encoder_tokenizer(
                            texts,
                            add_special_tokens=True,
                            padding=False,
                            truncation=False,
                        )["input_ids"]
                        records = []
                        for row, qwen_ids, encoder_ids in zip(
                            rows, qwen_values, modern, strict=True
                        ):
                            encoder_ids = [int(value) for value in encoder_ids]
                            if (
                                encoder_ids[0] != encoder_tokenizer.cls_token_id
                                or encoder_ids[-1] != encoder_tokenizer.sep_token_id
                            ):
                                raise RuntimeError(
                                    "ModernBERT native special-token framing changed"
                                )
                            source_id = str(row["source_id"])
                            source_index = int(row["source_index"])
                            source_ids.append(source_id)
                            source_indices.append(source_index)
                            records.append(
                                {
                                    "source_index": source_index,
                                    "source_id": source_id,
                                    "qwen_length": len(qwen_ids),
                                    "input_ids": qwen_ids,
                                    "profile_token_roles": row["profile_token_roles"],
                                    "profile_field_ids": row["profile_field_ids"],
                                    "encoder_length": len(encoder_ids),
                                    "encoder_input_ids": encoder_ids,
                                }
                            )
                        writer.write_batch(
                            pa.RecordBatch.from_pylist(
                                records, schema=_paired_arrow_schema()
                            )
                        )
                        written += len(records)
            if written != selected_count:
                raise RuntimeError(f"Paired cache wrote {written}/{selected_count} rows")
            split_metadata[split] = {
                "filename": PAIRED_CACHE_DATA_FILENAMES[split],
                "record_count": written,
                "source_record_count": int(source_split["record_count"]),
                "selection": "first_rows",
                "source_ids_sha256": _sequence_sha256(source_ids),
                "source_indices_sha256": _sequence_sha256(source_indices),
            }

        manifest = {
            "complete": True,
            "schema_version": PAIRED_CACHE_SCHEMA_VERSION,
            "algorithm": PAIRED_CACHE_ALGORITHM,
            "build_command": build_command,
            "profile_keys": list(PROFILE_KEYS),
            "profile_serialization": PROFILE_SERIALIZATION,
            "source_cache_manifest_sha256": _sha256_json(source_manifest),
            "source_dataset": source_manifest.get("dataset"),
            "split_seed": source_manifest.get("split_seed"),
            "validation_fraction": source_manifest.get("validation_fraction"),
            "qwen_repository": qwen_repository,
            "qwen_revision": qwen_revision,
            "qwen_tokenizer_fingerprint": expected_qwen_fingerprint,
            "encoder_repository": encoder_repository,
            "encoder_revision": encoder_revision,
            "encoder_tokenizer_fingerprint": tokenizer_fingerprint(
                encoder_tokenizer
            ),
            "encoder_special_tokens": {
                "cls_token_id": encoder_tokenizer.cls_token_id,
                "sep_token_id": encoder_tokenizer.sep_token_id,
                "pad_token_id": encoder_tokenizer.pad_token_id,
            },
            "splits": split_metadata,
        }
        (temp_path / CACHE_MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _promote_cache(temp_path, destination, force)
        return manifest
    except BaseException:
        if temp_path.exists():
            shutil.rmtree(temp_path)
        raise


class CachedPairedPrivasisProfileDataset(TorchDataset):
    """Read and strictly validate one paired-cache split."""

    def __init__(
        self,
        args,
        cache_path: str,
        split: str,
        tokenizer: PreTrainedTokenizerBase | None = None,
        encoder_tokenizer: PreTrainedTokenizerBase | None = None,
        num_samples: int | None = None,
        qwen_repository: str = QWEN_REPOSITORY,
        qwen_revision: str = QWEN_REVISION,
        encoder_repository: str = MODERNBERT_REPOSITORY,
        encoder_revision: str = MODERNBERT_REVISION,
        precompute_command: str = (
            "python -m src.edit_regen.data.precompute_privasis_profile_pairs"
        ),
        **kwargs,
    ) -> None:
        del args
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.cache_path = Path(cache_path)
        self.split = split
        self.precompute_command = precompute_command
        try:
            self.manifest = json.loads(
                (self.cache_path / CACHE_MANIFEST_FILENAME).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError) as error:
            self._cache_error(f"manifest cannot be read ({error})")
        expected = {
            "complete": True,
            "schema_version": PAIRED_CACHE_SCHEMA_VERSION,
            "algorithm": PAIRED_CACHE_ALGORITHM,
            "profile_keys": list(PROFILE_KEYS),
            "profile_serialization": PROFILE_SERIALIZATION,
            "qwen_repository": qwen_repository,
            "qwen_revision": qwen_revision,
            "encoder_repository": encoder_repository,
            "encoder_revision": encoder_revision,
        }
        for key, value in expected.items():
            if self.manifest.get(key) != value:
                self._cache_error(
                    f"manifest {key}={self.manifest.get(key)!r}, expected {value!r}"
                )
        if tokenizer is not None and self.manifest.get(
            "qwen_tokenizer_fingerprint"
        ) != tokenizer_fingerprint(tokenizer):
            self._cache_error("Qwen tokenizer fingerprint does not match")
        if encoder_tokenizer is not None and self.manifest.get(
            "encoder_tokenizer_fingerprint"
        ) != tokenizer_fingerprint(encoder_tokenizer):
            self._cache_error("ModernBERT tokenizer fingerprint does not match")
        split_manifest = self.manifest.get("splits", {}).get(split)
        if not isinstance(split_manifest, Mapping):
            self._cache_error(f"manifest has no {split!r} split")
        arrow_path = self.cache_path / str(split_manifest.get("filename"))
        self._dataset = _ArrowRows(arrow_path)
        if self._dataset.column_names != _paired_arrow_schema().names:
            self._cache_error("Arrow schema or column order is incompatible")
        if len(self._dataset) != split_manifest.get("record_count"):
            self._cache_error("Arrow record count does not match manifest")

        source_ids = self._dataset.column_values("source_id")
        source_indices = self._dataset.column_values("source_index")
        if _sequence_sha256(source_ids) != split_manifest.get("source_ids_sha256"):
            self._cache_error("source ID identity hash does not match")
        if _sequence_sha256(source_indices) != split_manifest.get(
            "source_indices_sha256"
        ):
            self._cache_error("source index identity hash does not match")
        available = len(self._dataset)
        self._base_length = (
            available if num_samples is None else min(int(num_samples), available)
        )
        self._duplicates = max(1, int(kwargs.get("n_duplicates", 1) or 1))
        lengths = self._dataset.column_values("qwen_length", stop=self._base_length)
        self._sequence_lengths = tuple(int(value) for value in lengths) * self._duplicates

    def _cache_error(self, reason: str) -> None:
        raise RuntimeError(
            f"Paired profile cache at {self.cache_path} is unavailable or stale: "
            f"{reason}. Build it with:\n  {self.precompute_command}"
        )

    @property
    def sequence_lengths(self) -> tuple[int, ...]:
        return self._sequence_lengths

    def set_epoch(self, epoch: int) -> None:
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
        qwen_ids = list(row["input_ids"])
        roles = list(row["profile_token_roles"])
        fields = list(row["profile_field_ids"])
        encoder_ids = list(row["encoder_input_ids"])
        if not (len(qwen_ids) == len(roles) == len(fields) == row["qwen_length"]):
            self._cache_error(f"row {index} has misaligned Qwen annotations")
        if len(encoder_ids) != row["encoder_length"]:
            self._cache_error(f"row {index} has a stale encoder length")
        return {
            "source_index": int(row["source_index"]),
            "source_id": str(row["source_id"]),
            "input_ids": qwen_ids,
            "profile_token_roles": roles,
            "profile_field_ids": fields,
            "encoder_input_ids": encoder_ids,
            "encoder_attention_mask": [1] * len(encoder_ids),
        }
