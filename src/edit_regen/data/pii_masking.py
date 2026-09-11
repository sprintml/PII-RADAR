"""AI4Privacy PII-masking samples for ReGen evaluation."""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from src.edit_regen.config import DataArguments
from src.edit_regen.config.arguments import PROJECT_ROOT

from .external_pii import RECORD_KINDS, ExternalPIIEvalDataset, ResolvedRecord
from .templates import ADDRESS_PART_GAP

DATASET_NAME = "ai4privacy/pii-masking-300k"
PINNED_REVISION = "c8c77895a005822682b66ab547fc0422579bc1d3"

# AI4Privacy label -> the shared PII taxonomy type
# (:data:`~src.edit_regen.data.contracts.PII_TAXONOMY_FIELDS`). The corpus
# names its labels its own way; the scoring, the reported per-type metrics and
# the conditioning profile all speak the taxonomy instead, so they line up with
# what the training templates replace. A type the taxonomy has no field for
# (TIME, TITLE, USERNAME, PASSWORD, GEOCOORD, ORGANIZATION, ADDRESS_SECONDARY,
# DATE without a birth cue, a standalone ADDRESS_BUILDINGNUM) is PII the editor
# is trained to copy.
LABEL_TYPES: dict[str, str] = {
    "GIVENNAME": "GIVEN_NAME",
    "MIDDLENAME": "GIVEN_NAME",
    "LASTNAME": "SURNAME",
    "EMAIL": "EMAIL",
    "TEL": "PHONE",
    "STREET": "ADDRESS_STREET",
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

# Header keys a frozen membership manifest pins, and which the loader checks
# against the task it is loaded into.
_MANIFEST_PROVENANCE = ("dataset", "revision", "data_file")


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


def resolve_manifest_path(manifest: str | Path) -> Path:
    """Resolve a manifest path, reading a relative one from the repository."""
    path = Path(manifest)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise ValueError(f"Benchmark manifest {str(path)!r} does not exist")
    return path


def read_membership_manifest(path: str | Path) -> tuple[dict[str, str], list[str]]:
    """Read a frozen benchmark manifest: ``# key: value`` header, then record ids.

    Membership is pinned as source record ids rather than as a copy of the
    records, so a taxonomy change alters how a record is *scored* and can never
    alter *which* records the benchmark holds.
    """
    header: dict[str, str] = {}
    record_ids: list[str] = []
    seen: set[str] = set()
    for line_number, raw_line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if record_ids:
                raise ValueError(
                    f"{path}:{line_number}: the header must precede every record id"
                )
            key, separator, value = line[1:].partition(":")
            if separator:
                header[key.strip()] = value.strip()
            continue
        if line in seen:
            raise ValueError(f"{path}:{line_number}: duplicate record id {line!r}")
        seen.add(line)
        record_ids.append(line)
    if not record_ids:
        raise ValueError(f"{path} lists no record ids")
    return header, record_ids


class AI4PrivacyEvalDataset(ExternalPIIEvalDataset):
    """Create token-aligned copy/edit targets from AI4Privacy masks.

    The source and target PII values are intentionally identical: this external
    dataset supplies detection/masking spans, not token-aligned alternative
    profiles. Consequently it is suitable for gate TPR/TNR evaluation, while a
    conditioned run's replacement accuracy is only same-value reconstruction.
    """

    annotation_source = "privacy_mask"
    label_types = LABEL_TYPES
    # ``language`` is task scope, ``not_selected`` is a frozen manifest holding
    # only part of the file, and ``no_pii`` / ``untargeted_only`` appear only
    # when a task explicitly asks for the pre-negatives behaviour.
    SKIP_REASONS = (
        "malformed", "language", "not_selected", "no_pii", "untargeted_only",
    )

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
        keep_negatives: bool = True,
        record_manifest: str | None = None,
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
        self.record_manifest = None if record_manifest is None else str(record_manifest)
        self.record_manifest_header: dict[str, str] = {}
        self._selected_ids: set[str] | None = None
        if self.record_manifest is not None:
            if len(selected_files) != 1:
                raise ValueError(
                    "record_manifest pins bare source ids, so it applies to a "
                    "single data file"
                )
            if num_samples is not None:
                raise ValueError(
                    "A frozen benchmark is the manifest; num_samples would "
                    "resample it"
                )
            manifest_path = resolve_manifest_path(self.record_manifest)
            self.record_manifest_header, self.record_ids = read_membership_manifest(
                manifest_path
            )
            self._selected_ids = set(self.record_ids)
            self._check_manifest_provenance(
                dataset_name=dataset_name,
                revision=revision,
                data_file=selected_files[0],
            )
        # A manifest lists the negatives it wants, so membership -- not a
        # filter -- decides what is kept.
        self.keep_negatives = bool(keep_negatives) or self._selected_ids is not None
        # Only a task reproducing the pre-negatives benchmarks asks for records
        # it can guarantee hold an edit.
        self.require_tokenized_pii = not self.keep_negatives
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
        for start, end, pii_type, value in _attach_building_to_street(
            sorted(masks), text
        ):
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

    def _check_manifest_provenance(
        self, *, dataset_name: str, revision: str | None, data_file: str
    ) -> None:
        """A frozen membership list is only valid for the file it was built on."""
        actual = {
            "dataset": str(dataset_name),
            "revision": str(revision),
            "data_file": str(data_file),
        }
        for key in _MANIFEST_PROVENANCE:
            pinned = self.record_manifest_header.get(key)
            if pinned is not None and pinned != actual[key]:
                raise ValueError(
                    f"Benchmark manifest {self.record_manifest!r} was built on "
                    f"{key}={pinned!r}, but this task reads {actual[key]!r}"
                )

    def _keep_record(self, record: Mapping[str, Any]) -> bool:
        """Decide whether one parsed record belongs to this benchmark."""
        if self._selected_ids is not None:
            if record["source_id"] not in self._selected_ids:
                self._skip_record("not_selected")
                return False
            return True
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

    def _check_manifest_membership(self) -> None:
        """Every pinned id must be present, and still be the kind it was built as."""
        found = {str(record["source_id"]) for record in self.samples}
        missing = [record_id for record_id in self.record_ids if record_id not in found]
        if missing:
            raise ValueError(
                f"Benchmark manifest {self.record_manifest!r} pins "
                f"{len(self.record_ids)} records but {len(missing)} are absent or "
                f"unparseable in {self.data_files[0]!r}; first: {missing[:5]}"
            )
        pinned = {
            kind: int(value)
            for kind in RECORD_KINDS
            if (value := self.record_manifest_header.get(f"{kind}_records"))
            is not None
        }
        drifted = {
            kind: (count, self.record_kind_counts[kind])
            for kind, count in pinned.items()
            if count != self.record_kind_counts[kind]
        }
        if drifted:
            # Membership is pinned, so the records are the same ones; what moved
            # is which of them the taxonomy now calls an edit. That changes what
            # the metrics mean, so it must not pass unremarked -- but it does not
            # invalidate the run, and the realized counts reach the artifact.
            warnings.warn(
                f"Benchmark manifest {self.record_manifest!r} records "
                f"{ {k: v[0] for k, v in drifted.items()} } but the current "
                f"taxonomy yields { {k: v[1] for k, v in drifted.items()} }; "
                "membership is unchanged, scoring is not",
                stacklevel=2,
            )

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
        if self._selected_ids is not None:
            self._check_manifest_membership()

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
    "read_membership_manifest",
    "resolve_manifest_path",
]
