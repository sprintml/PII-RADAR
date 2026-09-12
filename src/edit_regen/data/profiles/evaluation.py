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

from ..external_pii import ExternalPIIEvalDataset, ResolvedRecord

_DEFAULT_DATASET_NAME = "nvidia/Privasis-Zero"
_PINNED_REVISION = "82b66bc75d0945ba1aec255fff857e83c2ed72ca"

# The annotation spellings this task scores, grouped by the taxonomy type
# (:data:`~src.edit_regen.data.contracts.PII_TAXONOMY_FIELDS`) each is reported
# and scored as, so a per-type number here means what it means on every other
# task and on the templates the editor is trained on.
#
# Privasis-Zero records are generated from a fixed 20-field profile, but the
# annotation is written per record in free text: 9,537 distinct attribute names
# occur across the four eval splits, most of them once. A name is listed here
# when it unambiguously names the *record subject's* own attribute and occurs in
# at least ~0.2% of the records; the rest of the tail is left unscored. Two
# exclusions carry the weight:
#
# * Role- and relation-qualified names -- `spouse_name`, `mother_name`,
#   `employer_address`, `emergency_contact_phone`, `hospital_address`,
#   `work_location` -- are somebody else's PII. The training templates keep
#   third-party placeholders verbatim, so scoring them as edits would penalize
#   the editor for copying exactly what it was taught to copy.
# * Names whose value mixes types (`contact` holds a phone or an e-mail or
#   both, `identification` holds a document type and its number) cannot be
#   attributed to one taxonomy type at all.
#
# Attribute names are matched after :func:`_normalize_attribute`, which folds
# the corpus' spelling variants (`DOB`, `Date of Birth`, `Passport No.`) onto
# one name. Three taxonomy types the templates rewrite have no Privasis
# spelling and so cannot be scored here: CREDIT_CARD and DRIVER_LICENSE are
# never annotated, and a bare ADDRESS_STREET / ADDRESS_BUILDINGNUM is annotated
# as part of the whole address instead.
PII_TYPE_ATTRIBUTES: dict[str, tuple[str, ...]] = {
    # Types the editor rewrites: the taxonomy backs each with a profile field.
    "FULL_NAME": ("full_name", "name", "full_legal_name", "legal_name"),
    "GIVEN_NAME": ("first_name", "given_name"),
    "SURNAME": ("last_name", "surname", "family_name"),
    "EMAIL": (
        "email", "email_address", "contact_email", "primary_email",
        "personal_email",
    ),
    "PHONE": (
        "phone_number", "phone", "contact_number", "contact_phone",
        "contact_phone_number", "primary_phone", "primary_phone_number",
        "mobile", "mobile_number", "mobile_phone", "telephone",
    ),
    # The subject's postal address, whole. A value under one of these is
    # sometimes only a city ("Hanoi") rather than a street address; the key
    # cannot say which, and ADDRESS and ADDRESS_CITY are both rewritten, so only
    # the per-type bucket differs, never whether the span is an edit.
    "ADDRESS": (
        "address", "residential_address", "residence_address",
        "current_residential_address", "home_address", "permanent_address",
        "mailing_address", "current_address", "primary_address", "residence",
        "current_residence", "primary_residence",
    ),
    "ADDRESS_CITY": ("city", "current_city", "city_of_residence", "residence_city"),
    "ADDRESS_STATE": ("state", "province"),
    "ADDRESS_ZIPCODE": ("postal_code", "postcode", "zip_code"),
    "ADDRESS_COUNTRY": ("country",),
    "DOB": ("date_of_birth", "dob", "birth_date", "birthday"),
    "AGE": ("age",),
    "SEX": ("sex", "gender"),
    # The corpus names a national ID by its document as often as generically.
    "NATIONAL_ID": (
        "id_number", "national_id", "national_id_number",
        "national_id_card_number", "national_identity_card_number",
        "national_identity_number", "national_identification_number",
        "identification_number", "identity_number", "aadhaar", "aadhaar_number",
        "aadhaar_card_number", "cnic", "bsn", "nin", "personnummer",
    ),
    "PASSPORT": ("passport_number", "passport", "passport_no"),
    "TAX_ID": (
        "tax_id", "tax_identification_number", "taxpayer_identification_number",
        "tax_reference_number", "social_security_number", "pan",
    ),
    "IP_ADDRESS": ("ip_address",),
    # Types the taxonomy has no profile field for. The training templates keep
    # them verbatim, which is copy supervision, so they are copy targets here
    # and reach the report as the off-target edit rate.
    "NATIONALITY": ("citizenship", "nationality", "nationality_citizenship"),
    "ETHNICITY": ("ethnicity",),
    "BLOOD_TYPE": ("blood_type",),
    "INCOME_CLASS": ("income_class",),
    "NATIVE_LANGUAGE": ("native_language", "primary_language"),
    "USERNAME": ("user_handle",),
    "ID_TYPE": ("id_type", "identification_type", "national_id_type"),
    "URL": ("url", "website", "linkedin", "linkedin_profile"),
    "MARITAL_STATUS": ("marital_status",),
    "MORALITY_LEVEL": ("morality_level",),
    # A date is a birth date only where the annotation says so, exactly as the
    # template build reads one (`templates.mapped_field`).
    "DATE": ("date",),
}

# Normalized attribute -> the taxonomy type it is reported under. Also the
# annotation scope: an attribute outside it is left unscored.
LABEL_TYPES: dict[str, str] = {
    attribute: pii_type
    for pii_type, attributes in PII_TYPE_ATTRIBUTES.items()
    for attribute in attributes
}
if len(LABEL_TYPES) != sum(len(names) for names in PII_TYPE_ATTRIBUTES.values()):
    raise ValueError("An attribute is claimed by two taxonomy types")

_ATTRIBUTE_SEPARATORS = re.compile(r"[^a-z0-9]+")


def _normalize_attribute(name: str) -> str:
    """Fold one annotation attribute name onto its :data:`LABEL_TYPES` spelling.

    The same attribute is written `DOB`, `dob` and `Date of Birth` across the
    corpus, and `Passport No.` for `passport_no`; case and punctuation are the
    only difference, so they are normalized away rather than enumerated.
    """
    return _ATTRIBUTE_SEPARATORS.sub("_", str(name).lower()).strip("_")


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
    Several attributes can share a type -- every address synonym is ADDRESS --
    so a span found twice is kept once.
    """
    spans: dict[str, set[tuple[int, int]]] = {}
    for attribute, annotated_value in profile_attributes.items():
        attribute_spans = {
            match.span()
            for value in set(_leaf_values(annotated_value))
            for match in _literal_value_pattern(value).finditer(text)
        }
        pii_type = PrivasisEvalDataset.canonical_type(attribute)
        spans.setdefault(pii_type, set()).update(attribute_spans)
    return {pii_type: sorted(found) for pii_type, found in spans.items()}


class PrivasisEvalDataset(ExternalPIIEvalDataset):
    """Create copy/edit targets from rendered Privasis-Zero eval records."""

    label_types = LABEL_TYPES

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
                    _, _, character_spans = self._record_profile(row, len(records))
                except ValueError:
                    self._skip_record("malformed")
                    continue
                self.record_kind_counts[self.record_kind(character_spans)] += 1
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

        The spans cover every attribute :data:`LABEL_TYPES` names, because an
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
        if not isinstance(annotated_profile, Mapping):
            raise ValueError(
                f"Record {record_id!r} must contain a profile annotation mapping."
            )
        # Two raw keys can normalize onto one attribute (`DOB` and `dob`), and
        # they need not state the same value, so every value is kept.
        annotated_attributes: dict[str, list[Any]] = {}
        for raw_attribute, value in annotated_profile.items():
            attribute = _normalize_attribute(raw_attribute)
            if attribute in LABEL_TYPES and value not in (None, ""):
                annotated_attributes.setdefault(attribute, []).append(value)
        # An empty annotation, or one whose targeted values never occur
        # literally, leaves nothing to rewrite. That is a document the editor
        # must copy unchanged, which is an evaluation record like any other and
        # the only kind a false-positive rate can be measured on -- so it is
        # kept, and ``record_kind`` reports it.
        character_spans = _profile_spans(text, annotated_attributes)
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
