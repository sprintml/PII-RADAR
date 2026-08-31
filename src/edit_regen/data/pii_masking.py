"""AI4Privacy PII-masking samples for ReGen evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from src.edit_regen.config import DataArguments

from .base import TaskDataset

DATASET_NAME = "ai4privacy/pii-masking-300k"
PINNED_REVISION = "c8c77895a005822682b66ab547fc0422579bc1d3"
MASK_SERIALIZATION = "ai4privacy-privacy-mask-v1"

_DEFAULT_ENGLISH_VALIDATION_FILE = (
    "data/validation/1english_openpii_8k.jsonl"
)


def _token_positions(
    offset_mapping: Sequence[tuple[int, int]],
    spans_by_type: Mapping[str, Sequence[tuple[int, int]]],
) -> dict[str, list[int]]:
    """Map exact character spans to every overlapping model token."""
    return {
        pii_type: sorted(
            {
                token_index
                for token_index, (token_start, token_end) in enumerate(
                    offset_mapping
                )
                for span_start, span_end in spans
                if token_start < span_end and token_end > span_start
            }
        )
        for pii_type, spans in spans_by_type.items()
    }


def _format_mask_profile(
    entries: Sequence[tuple[int, int, str, str]],
) -> str:
    """Serialize mask labels and values in source occurrence order."""
    parts: list[str] = []
    seen: set[tuple[str, str]] = set()
    for _, _, raw_label, value in sorted(entries):
        label = raw_label.strip().lower()
        key = (label, value)
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{label}: {value}")
    return "; ".join(parts)


class AI4PrivacyEvalDataset(TaskDataset):
    """Create token-aligned copy/edit targets from AI4Privacy masks.

    The source and target PII values are intentionally identical: this external
    dataset supplies detection/masking spans, not token-aligned alternative
    profiles. Consequently it is suitable for gate TPR/TNR evaluation, while a
    conditioned run's replacement accuracy is only same-value reconstruction.
    """

    annotation_source = "privacy_mask"
    conditioning_profile_serialization = MASK_SERIALIZATION

    def __init__(
        self,
        args: DataArguments,
        tokenizer: PreTrainedTokenizer,
        split: str = "validation",
        encoder_tokenizer: PreTrainedTokenizerBase | None = None,
        dataset_name: str = DATASET_NAME,
        revision: str = PINNED_REVISION,
        data_file: str | None = None,
        data_files: Sequence[str] | None = None,
        language: str | None = None,
        languages: Sequence[str] | None = None,
        cache_dir: str | None = None,
        num_samples: int | None = None,
        **kwargs,
    ) -> None:
        if tokenizer is None:
            raise ValueError("tokenizer is required for AI4PrivacyEvalDataset")
        copy_token_id = getattr(tokenizer, "copy_token_id", None)
        if copy_token_id is None:
            raise ValueError(
                "AI4PrivacyEvalDataset requires a tokenizer with copy_token_id; "
                "load the tokenizer through RegenTokenizer"
            )
        if not dataset_name:
            raise ValueError("dataset_name is required for AI4PrivacyEvalDataset")
        if dataset_name == DATASET_NAME and revision != PINNED_REVISION:
            raise ValueError(
                f"{DATASET_NAME} must use revision {PINNED_REVISION}"
            )
        if not split:
            raise ValueError("split is required for AI4PrivacyEvalDataset")
        if data_file is not None and data_files is not None:
            raise ValueError("Specify data_file or data_files, not both")
        if data_files is not None and (
            isinstance(data_files, (str, bytes))
            or not isinstance(data_files, Sequence)
        ):
            raise ValueError("data_files must be a sequence of paths")
        if languages is not None and (
            isinstance(languages, (str, bytes))
            or not isinstance(languages, Sequence)
        ):
            raise ValueError("languages must be a sequence of names")
        selected_files = (
            list(data_files)
            if data_files is not None
            else [data_file or _DEFAULT_ENGLISH_VALIDATION_FILE]
        )
        if not selected_files or any(
            not isinstance(path, str) or not path for path in selected_files
        ):
            raise ValueError("AI4Privacy data files must be non-empty strings")

        self.tokenizer = tokenizer
        self.encoder_tokenizer = encoder_tokenizer
        self.copy_token_id = int(copy_token_id)
        self.dataset_name = str(dataset_name)
        self.revision = str(revision)
        self.split = str(split)
        self.data_files = selected_files
        self.language = None if language is None else str(language)
        self.languages = [] if languages is None else [str(x) for x in languages]
        self.cache_dir = cache_dir
        self.skipped_record_count = 0
        self.source_record_count = 0
        self._observed_languages: set[str] = set()
        self._observed_labels: set[str] = set()
        super().__init__(
            args=args,
            metadata_paths=[
                f"hf://datasets/{self.dataset_name}@{self.revision}/{path}"
                for path in self.data_files
            ],
            num_samples=num_samples,
            **kwargs,
        )
        if not self.languages:
            self.languages = sorted(self._observed_languages)
        self.conditioning_profile_fields = sorted(
            label.lower() for label in self._observed_labels
        )
        self.pii_types = sorted(self._observed_labels)

    @staticmethod
    def _parse_record(
        row: Mapping[str, Any],
        *,
        source_file: str,
        source_index: int,
    ) -> dict[str, Any]:
        record_id = str(row.get("id", source_index))
        text = row.get("source_text")
        if not isinstance(text, str) or not text:
            raise ValueError(f"Record {record_id!r} has no source_text")
        raw_masks = row.get("privacy_mask")
        if not isinstance(raw_masks, Sequence) or isinstance(
            raw_masks, (str, bytes)
        ):
            raise ValueError(f"Record {record_id!r} has invalid privacy_mask")
        if not raw_masks:
            raise ValueError(f"Record {record_id!r} has no PII masks")

        spans_by_type: dict[str, set[tuple[int, int]]] = {}
        entries: set[tuple[int, int, str, str]] = set()
        for raw_mask in raw_masks:
            if not isinstance(raw_mask, Mapping):
                raise ValueError(f"Record {record_id!r} has a non-mapping mask")
            label = raw_mask.get("label")
            start = raw_mask.get("start")
            end = raw_mask.get("end")
            value = raw_mask.get("value")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Record {record_id!r} has an invalid PII label")
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or not 0 <= start < end <= len(text)
            ):
                raise ValueError(f"Record {record_id!r} has invalid PII offsets")
            if not isinstance(value, str) or text[start:end] != value:
                raise ValueError(
                    f"Record {record_id!r} has a PII value/offset mismatch"
                )
            normalized_label = label.strip()
            spans_by_type.setdefault(normalized_label, set()).add((start, end))
            entries.add((start, end, normalized_label, value))

        language = row.get("language")
        if language is not None and not isinstance(language, str):
            raise ValueError(f"Record {record_id!r} has an invalid language")
        return {
            "record_id": f"{source_file}:{record_id}",
            "text": text,
            "language": language,
            "spans_by_type": {
                pii_type: sorted(spans)
                for pii_type, spans in spans_by_type.items()
            },
            "profile_entries": sorted(entries),
        }

    def add_samples(self) -> None:
        if self.num_samples == 0:
            return
        for data_file in self.data_files:
            local_path = hf_hub_download(
                repo_id=self.dataset_name,
                filename=data_file,
                repo_type="dataset",
                revision=self.revision,
                cache_dir=self.cache_dir,
            )
            with Path(local_path).open("r", encoding="utf-8") as handle:
                for source_index, line in enumerate(handle):
                    if not line.strip():
                        continue
                    self.source_record_count += 1
                    try:
                        raw_row = json.loads(line)
                        if not isinstance(raw_row, Mapping):
                            raise ValueError("JSON line must contain a mapping")
                        record = self._parse_record(
                            raw_row,
                            source_file=data_file,
                            source_index=source_index,
                        )
                        record_language = record.get("language")
                        if self.language is not None and (
                            record_language != self.language
                        ):
                            raise ValueError("Record language does not match task")
                        if self.languages and record_language not in self.languages:
                            raise ValueError("Record language is outside task scope")
                    except (json.JSONDecodeError, ValueError):
                        self.skipped_record_count += 1
                        continue
                    self.samples.append(record)
                    language = record.get("language")
                    if language:
                        self._observed_languages.add(str(language))
                    self._observed_labels.update(record["spans_by_type"])
                    if (
                        self.num_samples is not None
                        and len(self.samples) >= self.num_samples
                    ):
                        return

    def _tokenize(
        self,
        text: str,
        *,
        record_id: str,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        try:
            tokenized = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
        except (NotImplementedError, TypeError, ValueError) as error:
            raise ValueError(
                "AI4PrivacyEvalDataset requires a fast tokenizer with offsets"
            ) from error
        offsets = tokenized.get("offset_mapping")
        if offsets is None:
            raise ValueError(
                "AI4PrivacyEvalDataset requires tokenizer offset_mapping"
            )
        input_ids = [int(value) for value in tokenized["input_ids"]]
        try:
            normalized_offsets = [
                (int(token_start), int(token_end))
                for token_start, token_end in offsets
            ]
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Tokenizer returned invalid offsets for record {record_id!r}"
            ) from error
        if len(input_ids) != len(normalized_offsets):
            raise ValueError(
                f"Tokenizer returned misaligned IDs for record {record_id!r}"
            )
        if self.tokenizer.eos_token_id is not None:
            input_ids.append(int(self.tokenizer.eos_token_id))
        return input_ids, normalized_offsets

    def _encode_profile(
        self,
        entries: Sequence[tuple[int, int, str, str]],
        *,
        record_id: str,
    ) -> list[int]:
        if self.encoder_tokenizer is None:
            raise ValueError("encoder_tokenizer is required to encode a profile")
        profile_text = _format_mask_profile(entries)
        if not profile_text:
            raise ValueError(f"Record {record_id!r} has an empty mask profile")
        tokenized = self.encoder_tokenizer(
            profile_text,
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )
        input_ids = [int(value) for value in tokenized["input_ids"]]
        if not input_ids:
            raise ValueError(
                f"Encoder tokenizer returned no tokens for record {record_id!r}"
            )
        return input_ids

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.samples[index]
        record_id = str(record["record_id"])
        input_ids, offsets = self._tokenize(
            str(record["text"]), record_id=record_id
        )
        pii_positions = _token_positions(offsets, record["spans_by_type"])
        pii_token_positions = {
            position for positions in pii_positions.values() for position in positions
        }
        if not pii_token_positions:
            raise ValueError(f"Record {record_id!r} has no tokenized PII positions")
        labels = [
            token_id if position in pii_token_positions else self.copy_token_id
            for position, token_id in enumerate(input_ids)
        ]
        sample = {
            "record_id": record_id,
            "language": record.get("language"),
            "text": record["text"],
            "input_ids": input_ids,
            "labels": labels,
            "pii_positions": pii_positions,
        }
        if self.encoder_tokenizer is not None:
            encoder_input_ids = self._encode_profile(
                record["profile_entries"], record_id=record_id
            )
            sample.update(
                {
                    "encoder_input_ids": encoder_input_ids,
                    "encoder_attention_mask": [1] * len(encoder_input_ids),
                }
            )
        return sample


__all__ = [
    "AI4PrivacyEvalDataset",
    "DATASET_NAME",
    "MASK_SERIALIZATION",
    "PINNED_REVISION",
]
