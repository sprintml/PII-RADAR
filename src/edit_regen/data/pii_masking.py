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
# Only the labels the editor rewrites reach the conditioning profile, so the
# serialization is not the one older artifacts recorded.
MASK_SERIALIZATION = "ai4privacy-targeted-mask-v1"

# AI4Privacy label -> the 10M profile field whose value replaces it, following
# the same label map the training templates were built with (see
# ``dataset_templates`` and :data:`~src.edit_regen.data.templates.SPAN_FIELDS`).
# A label absent here is PII the editor is trained to copy: TIME, DATE without
# a birth cue, TITLE, USERNAME, PASS, GEOCOORD, CARDISSUER, and a BUILDING that
# does not adjoin a street.
TARGETED_FIELDS: dict[str, str] = {
    "GIVENNAME": "given_name",
    "MIDDLENAME": "given_name",
    "LASTNAME": "last_name",
    "EMAIL": "email",
    "TEL": "phone_number",
    "STREET": "address",
    "SECADDRESS": "full_address",
    "CITY": "city",
    "STATE": "state",
    "POSTCODE": "postcode",
    "COUNTRY": "country",
    "BOD": "date_of_birth",
    "AGE": "age",
    "SEX": "sex",
    "IP": "ip_address",
    "IDCARD": "national_id",
    "SOCIALNUMBER": "national_id",
    "TAXNUM": "tax_id",
    "PASSPORT": "passport",
    "DRIVERLICENSE": "driver_license",
    "CREDITCARDNUMBER": "credit_card_number",
}
# AI4Privacy numbers a person's name parts (``LASTNAME1`` first surname,
# ``LASTNAME2`` second); the number is kept in the reported type but is not
# part of the label map.
_LABEL_INDEX = re.compile(r"\d+$")

_DEFAULT_ENGLISH_VALIDATION_FILE = (
    "data/validation/1english_openpii_8k.jsonl"
)


def _attach_building_to_street(
    masks: Sequence[tuple[int, int, str, str]],
    text: str,
) -> list[tuple[int, int, str, str]]:
    """Relabel a building number that adjoins a street as part of that street.

    The training templates merge the two into one ``<ADDRESS_STREET>``
    placeholder whenever only whitespace, a comma or a ``No.`` separates them,
    so ``12 Baker Street`` is a single replaced span there. A building number
    standing alone keeps its template value, and stays a copy target here.
    """
    adjusted = list(masks)
    for index, (start, end, label, value) in enumerate(masks):
        if label != "BUILDING":
            continue
        before = masks[index - 1] if index else None
        after = masks[index + 1] if index + 1 < len(masks) else None
        adjoins = (
            before is not None
            and before[2] == "STREET"
            and ADDRESS_PART_GAP.match(text[before[1] : start])
        ) or (
            after is not None
            and after[2] == "STREET"
            and ADDRESS_PART_GAP.match(text[end : after[0]])
        )
        if adjoins:
            adjusted[index] = (start, end, "STREET", value)
    return adjusted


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


class AI4PrivacyEvalDataset(ExternalPIIEvalDataset):
    """Create token-aligned copy/edit targets from AI4Privacy masks.

    The source and target PII values are intentionally identical: this external
    dataset supplies detection/masking spans, not token-aligned alternative
    profiles. Consequently it is suitable for gate TPR/TNR evaluation, while a
    conditioned run's replacement accuracy is only same-value reconstruction.
    """

    annotation_source = "privacy_mask"
    conditioning_profile_serialization = MASK_SERIALIZATION
    targeted_fields = TARGETED_FIELDS

    @classmethod
    def targeted_field(cls, pii_type: str) -> str | None:
        return cls.targeted_fields.get(_LABEL_INDEX.sub("", str(pii_type)))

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
        # The profile states the values the editor is asked to replace, and
        # nothing else: the rest of the annotation is PII it must copy.
        self.conditioning_profile_fields = sorted(
            label.lower()
            for label in self._observed_labels
            if self.targeted_field(label) is not None
        )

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
            masks.append((start, end, label.strip(), value))

        spans_by_type: dict[str, set[tuple[int, int]]] = {}
        entries: set[tuple[int, int, str, str]] = set()
        for start, end, pii_type, value in _attach_building_to_street(
            sorted(masks), text
        ):
            spans_by_type.setdefault(pii_type, set()).add((start, end))
            if cls.targeted_field(pii_type) is not None:
                entries.add((start, end, pii_type, value))
        # Nothing to condition on and nothing to rewrite: the record annotates
        # only PII outside the profile schema.
        if not entries:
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

    def _resolve_record(self, index: int) -> ResolvedRecord:
        record = self.samples[index]
        record_id = str(record["record_id"])
        return ResolvedRecord(
            record_id=record_id,
            text=str(record["text"]),
            spans_by_type=record["spans_by_type"],
            profile_text=_format_mask_profile(record["profile_entries"]),
            extra={"language": record.get("language")},
        )


__all__ = [
    "AI4PrivacyEvalDataset",
    "DATASET_NAME",
    "MASK_SERIALIZATION",
    "PINNED_REVISION",
]
