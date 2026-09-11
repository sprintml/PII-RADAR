"""AI4Privacy PII-masking samples for ReGen evaluation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from src.edit_regen.config import DataArguments

from .external_pii import ExternalPIIEvalDataset, ResolvedRecord
from .templates import ADDRESS_PART_GAP

DATASET_NAME = "ai4privacy/pii-masking-300k"
PINNED_REVISION = "c8c77895a005822682b66ab547fc0422579bc1d3"

# AI4Privacy label -> the shared PII taxonomy type
# (:data:`~src.edit_regen.data.contracts.PII_TAXONOMY_FIELDS`). The corpus
# names its labels its own way; the scoring, the reported per-type metrics and
# the conditioning profile all speak the taxonomy instead, so they line up with
# what the training templates replace. A type the taxonomy has no field for
# (TIME, TITLE, USERNAME, PASSWORD, GEOCOORD, ORGANIZATION, DATE without a
# birth cue, a standalone ADDRESS_BUILDINGNUM) is PII the editor is trained to
# copy.
LABEL_TYPES: dict[str, str] = {
    "GIVENNAME": "GIVEN_NAME",
    "MIDDLENAME": "GIVEN_NAME",
    "LASTNAME": "SURNAME",
    "EMAIL": "EMAIL",
    "TEL": "PHONE",
    "STREET": "ADDRESS_STREET",
    "BUILDING": "ADDRESS_BUILDINGNUM",
    "SECADDRESS": "ADDRESS",
    "CITY": "ADDRESS_CITY",
    "STATE": "ADDRESS_STATE",
    "POSTCODE": "ADDRESS_ZIPCODE",
    "COUNTRY": "ADDRESS_COUNTRY",
    "BOD": "DOB",
    "DATE": "DATE",
    "AGE": "AGE",
    "SEX": "SEX",
    "IP": "IP_ADDRESS",
    "IDCARD": "NATIONAL_ID",
    "SOCIALNUMBER": "NATIONAL_ID",
    "TAXNUM": "TAX_ID",
    "PASSPORT": "PASSPORT",
    "DRIVERLICENSE": "DRIVER_LICENSE",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "CARDISSUER": "ORGANIZATION",
    "TIME": "TIME",
    "TITLE": "TITLE",
    "USERNAME": "USERNAME",
    "PASS": "PASSWORD",
    "GEOCOORD": "GEOCOORD",
}
# AI4Privacy numbers the parts of one person's name (``LASTNAME1`` first
# surname, ``LASTNAME2`` second), which are one taxonomy type between them.
_LABEL_INDEX = re.compile(r"\d+$")

_DEFAULT_ENGLISH_VALIDATION_FILE = (
    "data/validation/1english_openpii_8k.jsonl"
)


def _attach_building_to_street(
    masks: Sequence[tuple[int, int, str, str]],
    text: str,
) -> list[tuple[int, int, str, str]]:
    """Relabel a building number that adjoins a street as part of that street.

    Both labels are taxonomy types here, as they are everywhere downstream.

    The training templates merge the two into one ``<ADDRESS_STREET>``
    placeholder whenever only whitespace, a comma or a ``No.`` separates them,
    so ``12 Baker Street`` is a single replaced span there. A building number
    standing alone keeps its template value, and stays a copy target here.
    """
    adjusted = list(masks)
    for index, (start, end, label, value) in enumerate(masks):
        if label != "ADDRESS_BUILDINGNUM":
            continue
        before = masks[index - 1] if index else None
        after = masks[index + 1] if index + 1 < len(masks) else None
        adjoins = (
            before is not None
            and before[2] == "ADDRESS_STREET"
            and ADDRESS_PART_GAP.match(text[before[1] : start])
        ) or (
            after is not None
            and after[2] == "ADDRESS_STREET"
            and ADDRESS_PART_GAP.match(text[end : after[0]])
        )
        if adjoins:
            adjusted[index] = (start, end, "ADDRESS_STREET", value)
    return adjusted


class AI4PrivacyEvalDataset(ExternalPIIEvalDataset):
    """Create token-aligned copy/edit targets from AI4Privacy masks.

    The source and target PII values are intentionally identical: this external
    dataset supplies detection/masking spans, not token-aligned alternative
    profiles. Consequently it is suitable for gate TPR/TNR evaluation, while a
    conditioned run's replacement accuracy is only same-value reconstruction.
    """

    annotation_source = "privacy_mask"
    label_types = LABEL_TYPES

    @classmethod
    def canonical_type(cls, label: str) -> str:
        return super().canonical_type(_LABEL_INDEX.sub("", str(label)))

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

        self.split = str(split)
        self.data_files = selected_files
        self.language = None if language is None else str(language)
        self.languages = [] if languages is None else [str(x) for x in languages]
        self.source_record_count = 0
        self._observed_languages: set[str] = set()
        self._observed_labels: set[str] = set()
        super().__init__(
            args=args,
            tokenizer=tokenizer,
            encoder_tokenizer=encoder_tokenizer,
            dataset_name=dataset_name,
            revision=revision,
            canonical_dataset_name=DATASET_NAME,
            pinned_revision=PINNED_REVISION,
            cache_dir=cache_dir,
            metadata_paths=[
                f"hf://datasets/{dataset_name}@{revision}/{path}"
                for path in selected_files
            ],
            num_samples=num_samples,
            **kwargs,
        )
        if not self.languages:
            self.languages = sorted(self._observed_languages)
        self.pii_types = sorted(self._observed_labels)

    @classmethod
    def _parse_record(
        cls,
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

        masks: list[tuple[int, int, str, str]] = []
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
            masks.append((start, end, cls.canonical_type(label.strip()), value))

        spans_by_type: dict[str, set[tuple[int, int]]] = {}
        for start, end, pii_type, value in _attach_building_to_street(
            sorted(masks), text
        ):
            spans_by_type.setdefault(pii_type, set()).add((start, end))
        # Nothing to rewrite: the record annotates only PII outside the profile
        # schema, so every one of its tokens is a copy target.
        if not any(
            cls.targeted_field(pii_type) is not None for pii_type in spans_by_type
        ):
            raise ValueError(f"Record {record_id!r} annotates no targeted PII")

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

    def _resolve_record(self, index: int) -> ResolvedRecord:
        record = self.samples[index]
        record_id = str(record["record_id"])
        return ResolvedRecord(
            record_id=record_id,
            text=str(record["text"]),
            spans_by_type=record["spans_by_type"],
            extra={"language": record.get("language")},
        )


__all__ = [
    "AI4PrivacyEvalDataset",
    "DATASET_NAME",
    "LABEL_TYPES",
    "PINNED_REVISION",
]
