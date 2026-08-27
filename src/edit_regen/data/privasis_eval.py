"""Privasis-Zero samples for ReGen copy-gate evaluation."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from transformers import PreTrainedTokenizer

from src.edit_regen.text_config import DataArguments

from .base import TaskDataset

_DEFAULT_DATASET_NAME = "nvidia/Privasis-Zero"
_PINNED_REVISION = "82b66bc75d0945ba1aec255fff857e83c2ed72ca"


def _mapping_field(value: Any, *, field_name: str, record_id: str) -> Mapping:
    """Parse a JSON-encoded mapping field from one Privasis-Zero row."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Record {record_id!r} has invalid JSON in {field_name!r}."
            ) from error
    if not isinstance(value, Mapping):
        raise ValueError(
            f"Record {record_id!r} must contain a mapping in {field_name!r}."
        )
    return value


def _leaf_values(value: Any) -> Iterator[str]:
    """Yield non-empty scalar strings from a nested annotation value."""
    if isinstance(value, Mapping):
        for nested_value in value.values():
            yield from _leaf_values(nested_value)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for nested_value in value:
            yield from _leaf_values(nested_value)
        return
    if value is None or isinstance(value, bool):
        return

    text = str(value)
    if text:
        yield text


def _literal_value_pattern(value: str) -> re.Pattern[str]:
    """Compile an exact match that cannot consume part of a larger word."""
    prefix = r"(?<!\w)" if value[0].isalnum() or value[0] == "_" else ""
    suffix = r"(?!\w)" if value[-1].isalnum() or value[-1] == "_" else ""
    return re.compile(f"{prefix}{re.escape(value)}{suffix}")


def _profile_spans(
    text: str,
    profile_attributes: Mapping[str, Any],
) -> dict[str, list[tuple[int, int]]]:
    """Locate every literal occurrence of the annotated profile values."""
    spans: dict[str, list[tuple[int, int]]] = {}
    for attribute, annotated_value in profile_attributes.items():
        attribute_spans = {
            match.span()
            for value in set(_leaf_values(annotated_value))
            for match in _literal_value_pattern(value).finditer(text)
        }
        spans[str(attribute)] = sorted(attribute_spans)
    return spans


def _token_positions(
    offset_mapping: Sequence[tuple[int, int]],
    profile_spans: Mapping[str, Sequence[tuple[int, int]]],
) -> dict[str, list[int]]:
    """Map profile character spans to all overlapping token positions."""
    return {
        attribute: sorted(
            {
                token_index
                for token_index, (token_start, token_end) in enumerate(offset_mapping)
                for span_start, span_end in spans
                if token_start < span_end and token_end > span_start
            }
        )
        for attribute, spans in profile_spans.items()
    }


class PrivasisEvalDataset(TaskDataset):
    """Create copy/edit targets from rendered Privasis-Zero eval records."""

    def __init__(
        self,
        args: DataArguments,
        tokenizer: PreTrainedTokenizer,
        subset: str,
        split: str,
        dataset_name: str = _DEFAULT_DATASET_NAME,
        revision: str = _PINNED_REVISION,
        cache_dir: str | None = None,
        record_field: str = "original_record",
        attributes_field: str = "annotated_attributes",
        streaming: bool = False,
        data_file: str | None = None,
        max_length: int | None = None,
        num_samples: int | None = None,
        **kwargs,
    ) -> None:
        if tokenizer is None:
            raise ValueError("tokenizer is required for PrivasisEvalDataset")
        copy_token_id = getattr(tokenizer, "copy_token_id", None)
        if copy_token_id is None:
            raise ValueError(
                "PrivasisEvalDataset requires a tokenizer with copy_token_id; "
                "load the tokenizer through RegenTokenizer"
            )
        if not dataset_name:
            raise ValueError("dataset_name is required for PrivasisEvalDataset")
        if dataset_name == _DEFAULT_DATASET_NAME and revision != _PINNED_REVISION:
            raise ValueError(
                f"{_DEFAULT_DATASET_NAME} must use revision {_PINNED_REVISION}"
            )
        if not subset:
            raise ValueError("subset is required for PrivasisEvalDataset")
        if not split:
            raise ValueError("split is required for PrivasisEvalDataset")
        if not record_field:
            raise ValueError("record_field is required for PrivasisEvalDataset")
        if not attributes_field:
            raise ValueError("attributes_field is required for PrivasisEvalDataset")
        if streaming and num_samples is None:
            raise ValueError("streaming Privasis evaluation requires num_samples")
        if streaming and not data_file:
            raise ValueError("streaming Privasis evaluation requires data_file")
        if max_length is not None:
            max_length = int(max_length)
            if max_length <= 0:
                raise ValueError("max_length must be positive")

        self.tokenizer = tokenizer
        self.copy_token_id = int(copy_token_id)
        self.dataset_name = str(dataset_name)
        self.subset = str(subset)
        self.split = str(split)
        self.revision = revision
        self.cache_dir = cache_dir
        self.record_field = str(record_field)
        self.attributes_field = str(attributes_field)
        self.streaming = bool(streaming)
        self.data_file = data_file
        self.max_length = max_length
        self.skipped_record_count = 0
        self._records = None
        super().__init__(
            args=args,
            metadata_paths=[f"hf://{self.dataset_name}/{self.subset}/{self.split}"],
            num_samples=num_samples,
            **kwargs,
        )

    def add_samples(self) -> None:
        if self.streaming:
            self._records = self._load_bounded_parquet()
            self.samples.extend(range(len(self._records)))
            return

        split_name = "valid" if self.split == "validation" else self.split
        filename = self.data_file or f"{self.subset}_{split_name}.parquet"
        local_path = hf_hub_download(
            repo_id=self.dataset_name,
            filename=filename,
            repo_type="dataset",
            revision=self.revision,
            cache_dir=self.cache_dir,
        )
        self._records = pq.read_table(local_path, memory_map=True)

        sample_count = len(self._records)
        if self.num_samples is not None:
            sample_count = min(sample_count, self.num_samples)
        self.samples.extend(range(sample_count))

    def _load_bounded_parquet(self) -> list[dict[str, Any]]:
        """Read only enough remote parquet row groups for ``num_samples``."""
        revision_suffix = f"@{self.revision}" if self.revision is not None else ""
        remote_path = f"datasets/{self.dataset_name}{revision_suffix}/{self.data_file}"
        columns = list(dict.fromkeys(("id", self.record_field, self.attributes_field)))
        records: list[dict[str, Any]] = []
        filesystem = HfFileSystem()
        with filesystem.open(remote_path, "rb") as parquet_file:
            parquet = pq.ParquetFile(parquet_file)
            for row_group_index in range(parquet.metadata.num_row_groups):
                remaining = self.num_samples - len(records)
                if remaining <= 0:
                    break
                table = parquet.read_row_group(row_group_index, columns=columns)
                for row in table.to_pylist():
                    try:
                        self._record_profile_spans(row, len(records))
                    except ValueError:
                        self.skipped_record_count += 1
                        continue
                    records.append(row)
                    if len(records) >= self.num_samples:
                        break
        return records

    def _row_at(self, source_index: int) -> Mapping[str, Any]:
        if isinstance(self._records, list):
            return self._records[source_index]
        return {
            name: self._records[name][source_index].as_py()
            for name in self._records.column_names
        }

    def _record_profile_spans(
        self,
        row: Mapping[str, Any],
        source_index: int,
    ) -> tuple[str, str, dict[str, list[tuple[int, int]]]]:
        """Validate one row and return its ID, text, and matched profile spans."""
        record_id = str(row.get("id", source_index))
        text = row.get(self.record_field)
        if not isinstance(text, str) or not text:
            raise ValueError(
                f"Record {record_id!r} must contain a non-empty "
                f"{self.record_field}."
            )
        attributes = _mapping_field(
            row.get(self.attributes_field),
            field_name=self.attributes_field,
            record_id=record_id,
        )
        profile_attributes = attributes.get("profile")
        if not isinstance(profile_attributes, Mapping) or not profile_attributes:
            raise ValueError(
                f"Record {record_id!r} must contain non-empty profile annotations."
            )
        character_spans = _profile_spans(text, profile_attributes)
        if not any(character_spans.values()):
            raise ValueError(
                f"Record {record_id!r} has no profile annotation that occurs "
                f"literally in {self.record_field}."
            )
        return record_id, text, character_spans

    def _tokenize(
        self,
        text: str,
        *,
        record_id: str,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        tokenizer_kwargs: dict[str, Any] = {
            "add_special_tokens": False,
            "return_offsets_mapping": True,
        }
        if self.max_length is not None:
            tokenizer_kwargs.update({"truncation": True, "max_length": self.max_length})
        try:
            tokenized = self.tokenizer(text, **tokenizer_kwargs)
        except (NotImplementedError, TypeError, ValueError) as error:
            raise ValueError(
                "PrivasisEvalDataset requires a fast tokenizer that supports "
                "return_offsets_mapping=True"
            ) from error
        if "offset_mapping" not in tokenized or tokenized["offset_mapping"] is None:
            raise ValueError(
                "PrivasisEvalDataset requires a tokenizer that returns "
                "offset_mapping when return_offsets_mapping=True"
            )

        input_ids = list(tokenized["input_ids"])
        try:
            offsets = [
                (int(token_start), int(token_end))
                for token_start, token_end in tokenized["offset_mapping"]
            ]
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Tokenizer returned invalid offsets for record {record_id!r}."
            ) from error
        if len(input_ids) != len(offsets):
            raise ValueError(
                f"Tokenizer returned misaligned IDs and offsets for record "
                f"{record_id!r}."
            )
        if self.tokenizer.eos_token_id is not None:
            input_ids.append(int(self.tokenizer.eos_token_id))
        return input_ids, offsets

    def __getitem__(self, index: int) -> dict[str, Any]:
        source_index = int(self.samples[index])
        row = self._row_at(source_index)
        if not isinstance(row, Mapping):
            raise ValueError(f"Privasis-Zero row {source_index} must be a mapping.")

        record_id, text, character_spans = self._record_profile_spans(row, source_index)
        input_ids, offsets = self._tokenize(text, record_id=record_id)
        pii_positions = _token_positions(offsets, character_spans)
        pii_token_positions = {
            position for positions in pii_positions.values() for position in positions
        }
        labels = [
            token_id if position in pii_token_positions else self.copy_token_id
            for position, token_id in enumerate(input_ids)
        ]
        return {
            "record_id": record_id,
            "text": text,
            "input_ids": input_ids,
            "labels": labels,
            "pii_positions": pii_positions,
        }
