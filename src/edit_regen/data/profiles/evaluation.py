"""Privasis-Zero samples for ReGen copy-gate evaluation."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from src.edit_regen.config import DataArguments

from ..contracts import PROFILE_KEYS
from ..external_pii import ExternalPIIEvalDataset, ResolvedRecord

_DEFAULT_DATASET_NAME = "nvidia/Privasis-Zero"
_PINNED_REVISION = "82b66bc75d0945ba1aec255fff857e83c2ed72ca"

# Privasis attribute -> the shared PII taxonomy type
# (:data:`~src.edit_regen.data.contracts.PII_TAXONOMY_FIELDS`), so this task
# reports its per-type metrics under the same names as every other one. The
# types the taxonomy has no profile field for (blood type, nationality,
# ethnicity, income class, native language, username, id type, url, marital
# status, morality level and the bare date) are PII the editor is trained to
# copy, and they are scored as copy targets.
LABEL_TYPES: dict[str, str] = {
    "age": "AGE",
    "blood_type": "BLOOD_TYPE",
    "citizenship": "NATIONALITY",
    "date": "DATE",
    "date_of_birth": "DOB",
    "email": "EMAIL",
    "ethnicity": "ETHNICITY",
    "first_name": "GIVEN_NAME",
    "id_number": "NATIONAL_ID",
    "id_type": "ID_TYPE",
    "income_class": "INCOME_CLASS",
    "last_name": "SURNAME",
    "marital_status": "MARITAL_STATUS",
    "morality_level": "MORALITY_LEVEL",
    "native_language": "NATIVE_LANGUAGE",
    "passport_number": "PASSPORT",
    "phone_number": "PHONE",
    "sex": "SEX",
    "url": "URL",
    "user_handle": "USERNAME",
}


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
    """Locate every literal occurrence of the annotated profile values.

    Keyed by taxonomy type, which is what the spans are scored and reported as.
    """
    spans: dict[str, list[tuple[int, int]]] = {}
    for attribute, annotated_value in profile_attributes.items():
        attribute_spans = {
            match.span()
            for value in set(_leaf_values(annotated_value))
            for match in _literal_value_pattern(value).finditer(text)
        }
        pii_type = PrivasisEvalDataset.canonical_type(attribute)
        spans.setdefault(pii_type, []).extend(attribute_spans)
    return {pii_type: sorted(found) for pii_type, found in spans.items()}


class PrivasisEvalDataset(ExternalPIIEvalDataset):
    """Create copy/edit targets from rendered Privasis-Zero eval records."""

    label_types = LABEL_TYPES

    # Spans are validated while collecting, and attributes that never occur
    # literally are kept as empty position lists.
    require_tokenized_pii = False

    def __init__(
        self,
        args: DataArguments,
        tokenizer: PreTrainedTokenizer,
        subset: str,
        split: str,
        encoder_tokenizer: PreTrainedTokenizerBase | None = None,
        dataset_name: str = _DEFAULT_DATASET_NAME,
        revision: str = _PINNED_REVISION,
        cache_dir: str | None = None,
        record_field: str = "original_record",
        attributes_field: str = "annotated_attributes",
        data_file: str | None = None,
        num_samples: int | None = None,
        **kwargs,
    ) -> None:
        if not subset:
            raise ValueError("subset is required for PrivasisEvalDataset")
        if not split:
            raise ValueError("split is required for PrivasisEvalDataset")
        if not record_field:
            raise ValueError("record_field is required for PrivasisEvalDataset")
        if not attributes_field:
            raise ValueError("attributes_field is required for PrivasisEvalDataset")
        self.subset = str(subset)
        self.split = str(split)
        self.record_field = str(record_field)
        self.attributes_field = str(attributes_field)
        self.data_file = data_file
        self._records: list[dict[str, Any]] = []
        super().__init__(
            args=args,
            tokenizer=tokenizer,
            encoder_tokenizer=encoder_tokenizer,
            dataset_name=dataset_name,
            revision=revision,
            canonical_dataset_name=_DEFAULT_DATASET_NAME,
            pinned_revision=_PINNED_REVISION,
            cache_dir=cache_dir,
            metadata_paths=[f"hf://{dataset_name}/{subset}/{split}"],
            num_samples=num_samples,
            **kwargs,
        )

    def add_samples(self) -> None:
        split_name = "valid" if self.split == "validation" else self.split
        filename = self.data_file or f"{self.subset}_{split_name}.parquet"
        local_path = hf_hub_download(
            repo_id=self.dataset_name,
            filename=filename,
            repo_type="dataset",
            revision=self.revision,
            cache_dir=self.cache_dir,
        )
        self._records = self._read_rows(pq.ParquetFile(local_path, memory_map=True))
        self.samples.extend(range(len(self._records)))

    def _read_rows(self, parquet: pq.ParquetFile) -> list[dict[str, Any]]:
        """Read row groups until ``num_samples`` records are kept, or the file ends.

        The corpus file holds two orders of magnitude more records than a
        bounded run reads, so decoding stops at the row group that fills the
        request rather than materialising the whole file.
        """
        limit = self.num_samples
        if limit is None:
            limit = parquet.metadata.num_rows
        columns = list(dict.fromkeys(("id", self.record_field, self.attributes_field)))
        records: list[dict[str, Any]] = []
        for row_group_index in range(parquet.metadata.num_row_groups):
            if len(records) >= limit:
                break
            table = parquet.read_row_group(row_group_index, columns=columns)
            for row in table.to_pylist():
                try:
                    self._record_profile(row, len(records))
                except ValueError:
                    self.skipped_record_count += 1
                    continue
                records.append(row)
                if len(records) >= limit:
                    break
        return records

    def _record_profile(
        self,
        row: Mapping[str, Any],
        source_index: int,
    ) -> tuple[str, str, dict[str, list[tuple[int, int]]]]:
        """Return one record and every span its annotation allows.

        The spans cover every attribute :data:`PROFILE_KEYS` allows, because an
        attribute the editor does not rewrite is still PII whose tokens must be
        scored as copied rather than as a missed edit.
        """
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
        annotated_profile = attributes.get("profile")
        if not isinstance(annotated_profile, Mapping) or not annotated_profile:
            raise ValueError(
                f"Record {record_id!r} must contain non-empty profile annotations."
            )
        annotated_attributes = {
            key: annotated_profile[key]
            for key in PROFILE_KEYS
            if annotated_profile.get(key) not in (None, "")
        }
        if not annotated_attributes:
            raise ValueError(
                f"Record {record_id!r} has no profile annotation allowed by "
                "PROFILE_KEYS."
            )
        character_spans = _profile_spans(text, annotated_attributes)
        if not any(
            spans
            for pii_type, spans in character_spans.items()
            if self.targeted_field(pii_type) is not None
        ):
            raise ValueError(
                f"Record {record_id!r} has no targeted profile annotation that "
                f"occurs literally in {self.record_field}."
            )
        return record_id, text, character_spans

    def _resolve_record(self, index: int) -> ResolvedRecord:
        source_index = int(self.samples[index])
        record_id, text, character_spans = self._record_profile(
            self._records[source_index], source_index
        )
        return ResolvedRecord(
            record_id=record_id,
            text=text,
            spans_by_type=character_spans,
        )
