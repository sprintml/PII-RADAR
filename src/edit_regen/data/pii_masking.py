"""AI4Privacy PII-masking samples for ReGen evaluation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizer

from src.edit_regen.config import DataArguments

from .external_pii import ExternalPIIEvalDataset, ResolvedRecord

DATASET_NAME = "ai4privacy/pii-masking-300k"
PINNED_REVISION = "c8c77895a005822682b66ab547fc0422579bc1d3"

# AI4Privacy label -> the shared PII taxonomy type
# (:data:`~src.edit_regen.data.contracts.PII_TAXONOMY_FIELDS`). The corpus
# names its labels its own way; the scoring, the reported per-type metrics and
# the conditioning profile all speak the taxonomy instead, so they line up with
# what the training templates replace. A type the taxonomy has no field for
# (TIME, TITLE, USERNAME, PASSWORD, GEOCOORD, ORGANIZATION, ADDRESS_SECONDARY,
# DATE without a birth cue) is PII the editor is trained to copy.
LABEL_TYPES: dict[str, str] = {
    "GIVENNAME": "GIVEN_NAME",
    "MIDDLENAME": "GIVEN_NAME",
    "LASTNAME": "SURNAME",
    "EMAIL": "EMAIL",
    "TEL": "PHONE",
    "STREET": "ADDRESS_STREET",
    # Targeted in its own right since the v5 mixture: the training templates
    # render `<ADDRESS_BUILDINGNUM>` from the `building_number` cut out of the
    # profile's address rather than merging it into the street beside it.
    "BUILDING": "ADDRESS_BUILDINGNUM",
    # A secondary unit designator (`Flat 494`, `Room 26`, `Box 596`) is not a
    # full address: the profile's `full_address` is `street, postcode, city,
    # country`, and no training template ever replaced a unit designator with
    # one. It is PII the editor copies.
    "SECADDRESS": "ADDRESS_SECONDARY",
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


class AI4PrivacyEvalDataset(ExternalPIIEvalDataset):
    """Create token-aligned copy/edit targets from AI4Privacy masks.

    The source and target PII values are intentionally identical: this external
    dataset supplies detection/masking spans, not token-aligned alternative
    profiles. Consequently it is suitable for gate TPR/TNR evaluation, while a
    conditioned run's replacement accuracy is only same-value reconstruction.
    """

    annotation_source = "privacy_mask"
    label_types = LABEL_TYPES
    # ``language`` is task scope; ``no_pii`` / ``untargeted_only`` appear only
    # when a task explicitly asks for the pre-negatives behaviour.
    SKIP_REASONS = ("malformed", "language", "no_pii", "untargeted_only")

    @classmethod
    def canonical_type(cls, label: str) -> str:
        return super().canonical_type(_LABEL_INDEX.sub("", str(label)))

    def __init__(
        self,
        args: DataArguments,
        tokenizer: PreTrainedTokenizer,
        split: str = "validation",
        dataset_name: str = DATASET_NAME,
        revision: str = PINNED_REVISION,
        data_file: str | None = None,
        data_files: Sequence[str] | None = None,
        language: str | None = None,
        languages: Sequence[str] | None = None,
        cache_dir: str | None = None,
        num_samples: int | None = None,
        keep_negatives: bool = True,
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
        self.keep_negatives = bool(keep_negatives)
        # Only a task reproducing the pre-negatives benchmarks asks for records
        # it can guarantee hold an edit.
        self.require_tokenized_pii = not self.keep_negatives
        self.source_record_count = 0
        self._observed_languages: set[str] = set()
        self._observed_labels: set[str] = set()
        super().__init__(
            args=args,
            tokenizer=tokenizer,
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
        # An empty mask list is not an error: AI4Privacy annotates that record
        # as holding no PII, which is the pure negative a false-positive rate
        # is measured on. Whether the benchmark wants it is the caller's
        # decision, so the parser reports the kind and raises only for data it
        # cannot read.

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
        for start, end, pii_type, _ in sorted(masks):
            spans_by_type.setdefault(pii_type, set()).add((start, end))
        # Nothing to rewrite means every one of the record's tokens is a copy
        # target: either it annotates no PII at all, or only PII outside the
        # profile schema.
        kind = cls.record_kind(spans_by_type)

        language = row.get("language")
        if language is not None and not isinstance(language, str):
            raise ValueError(f"Record {record_id!r} has an invalid language")
        return {
            "source_id": record_id,
            "record_id": f"{source_file}:{record_id}",
            "text": text,
            "language": language,
            "kind": kind,
            "spans_by_type": {
                pii_type: sorted(spans)
                for pii_type, spans in spans_by_type.items()
            },
        }

    def _keep_record(self, record: Mapping[str, Any]) -> bool:
        """Decide whether one parsed record belongs to this benchmark."""
        language = record.get("language")
        if self.language is not None and language != self.language:
            self._skip_record("language")
            return False
        if self.languages and language not in self.languages:
            self._skip_record("language")
            return False
        if record["kind"] != "targeted" and not self.keep_negatives:
            self._skip_record(record["kind"])
            return False
        return True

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
                    except (json.JSONDecodeError, ValueError):
                        self._skip_record("malformed")
                        continue
                    if not self._keep_record(record):
                        continue
                    self.samples.append(record)
                    self.record_kind_counts[record["kind"]] += 1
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
