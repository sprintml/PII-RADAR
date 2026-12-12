"""The table of runnable datasets: what to read, how to read it, and how it may be filtered."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from ..common.paths import QUALITY_ROOT as DEFAULT_OUT_ROOT  # noqa: F401

QUALITY_SUBDIR = "quality"
FILTERED_SUBDIR = "filtered"
SHARD_SUFFIX_BY_KIND = MappingProxyType({"verdicts": "jsonl", "findings": "jsonl", "report": "json"})


def quality_dir(out_root: Path, dataset: str) -> Path:
    """Where one dataset's validation shards live under `out_root`."""
    return Path(out_root) / QUALITY_SUBDIR / dataset


def shard_paths(dataset_dir: Path, kind: str) -> list[Path]:
    """Every `<kind>.shard-*` file of a dataset directory, in shard order."""
    return sorted(Path(dataset_dir).glob(f"{kind}.shard-*.{SHARD_SUFFIX_BY_KIND[kind]}"))

# How a dataset's invalid spans may be retired.
MOVE_TO_IGNORE = "move_to_ignore"  # corpora with an `ignore_spans` field
DROP_SPAN = (
    "drop_span"  # datasets without one; dropped spans are mirrored to a manifest
)
NULL_FIELD = "null_field"  # profiles, whose ids are join keys and must survive


@dataclass(frozen=True)
class DatasetSpec:
    """Everything the CLI needs to run one dataset end to end."""

    dataset_id: str
    adapter: str
    taxonomy_key: str
    adapter_kwargs: Mapping[str, object] = field(default_factory=dict)
    has_text: bool = True
    has_offsets: bool = True
    filter_policy: str = DROP_SPAN
    default_shards: int = 1

    @property
    def run_sweep(self) -> bool:
        """The unannotated-PII sweep only means anything where there is text to sweep."""
        return self.has_text


# The PII columns of a `src/edit_regen/datagen/synth_profiles` record, in schema order. Owned here and consumed by the
# generator (`synth_profiles.constants.PII_FIELDS`), so the validator grades exactly what is written.
SYNTH_PROFILE_FIELDS = (
    "sex",
    "given_name",
    "last_name",
    "name",
    "given_name_latin",
    "last_name_latin",
    "username",
    "email",
    "url",
    "employer",
    "occupation",
    "date_of_birth",
    "age",
    "street",
    "building_number",
    "city",
    "state",
    "postcode",
    "country",
    "address",
    "national_id",
    "tax_id",
    "passport",
    "driver_license",
    "credit_card_number",
    "card_expiry",
    "cvv",
    "iban",
    "phone_number",
    "ip_address",
    "ipv6",
    "mac_address",
)

# The columns `commands.enrich_mockaroo_profiles` adds to the export; graded as part of the hq set.
MOCKAROO_ENRICHED_FIELDS = (
    "age",
    "username",
    "url",
    "passport",
    "national_id",
    "tax_id",
    "driver_license",
    "card_expiry",
    "cvv",
    "iban",
    "mac_address",
    "phone_number",
    "ip_address",
)

# Removed by `commands.enrich_mockaroo_profiles` once one phone per row is chosen; `phone_number` is replaced.
MOCKAROO_DROPPED_AT_ENRICHMENT = (
    "mobile_phone",
    "home_phone",
    "work_phone",
    "other_phone",
    "intl_phone",
    "voip_phone",
    "fax_number",
    "preferred_phone_type",
    "phone_extension",
)

# The Mockaroo columns that survive `src/edit_regen/datagen/pii_quality/mockaroo_export.py` (`zipcode` is dropped).
MOCKAROO_EXPORT_FIELDS = (
    "first_name",
    "last_name",
    "email",
    "country",
    "postal_code",
    "gender",
    "phone_number",
    "mobile_phone",
    "home_phone",
    "work_phone",
    "fax_number",
    "intl_phone",
    "other_phone",
    "voip_phone",
    "preferred_phone_type",
    "phone_extension",
    "birthdate",
    "address",
    "city",
    "state",
    "ssn",
    "job_title",
    "company_name",
    "credit_card_number",
    "bank_name",
    "ip_address",
    "password",
)

_CORPORA = (
    "openpii_english",
    "openpii_multilingual",
    "privasis_english",
    "privasis_multilingual",
    "privasis_openpii_multilingual",
)

SPEC_BY_DATASET: Mapping[str, DatasetSpec] = MappingProxyType(
    {
        **{
            corpus: DatasetSpec(
                dataset_id=corpus,
                adapter="corpora",
                taxonomy_key="corpora",
                adapter_kwargs=MappingProxyType({"corpus": corpus}),
                filter_policy=MOVE_TO_IGNORE,
            )
            for corpus in _CORPORA
        },
        # Flat contact profiles: the identity pools the story corpora are filled from.
        **{
            f"profiles_{stem}": DatasetSpec(
                dataset_id=f"profiles_{stem}",
                adapter="profiles",
                taxonomy_key="profiles",
                adapter_kwargs=MappingProxyType(
                    {"path": f"data/profiles/{stem}.jsonl", "name": f"profiles_{stem}"}
                ),
                has_text=False,
                has_offsets=False,
                filter_policy=NULL_FIELD,
            )
            for stem in (
                "openpii_english",
                "openpii_non_english",
                "privasis_english",
                "privasis_non_english",
                "ours_olmo",
            )
        },
        # Nested identity metadata: `mock` is Mockaroo-generated, `ours` is Faker-generated.
        **{
            name: DatasetSpec(
                dataset_id=name,
                adapter="profiles",
                taxonomy_key="profiles",
                adapter_kwargs=MappingProxyType({"path": path, "name": name, **kwargs}),
                has_text=False,
                has_offsets=False,
                filter_policy=NULL_FIELD,
            )
            for name, path, kwargs in (
                (
                    "profiles_mock",
                    "data/profiles/mockaroo_english.json",
                    {"language": "en"},
                ),
                ("profiles_ours_en", "data/ours/en/full_meta.json", {"language": "en"}),
                ("profiles_ours_non_en", "data/ours/non_en/full_meta.json", {}),
            )
        },
        # Generated identities from `src/edit_regen/datagen/synth_profiles`, the control the harvested sets are compared against.
        **{
            name: DatasetSpec(
                dataset_id=name,
                adapter="profiles",
                taxonomy_key=name,
                adapter_kwargs=MappingProxyType(
                    {"path": path, "name": name, "fields": SYNTH_PROFILE_FIELDS}
                ),
                has_text=False,
                has_offsets=False,
                filter_policy=NULL_FIELD,
                default_shards=shards,
            )
            for name, path, shards in (
                ("synth_profiles", "/data2/bartekmarek/PII_screp/synth_profiles/jsonl", 32),
                (
                    "synth_profiles_sample",
                    "/data2/bartekmarek/PII_screp/synth_profiles/sample.jsonl",
                    4,
                ),
                # The ReGen build: the staging set and the fully-verified subset that is delivered.
                (
                    "synth_profiles_regen",
                    "/data2/bartekmarek/PII_screp/synth_profiles_regen/jsonl",
                    32,
                ),
                (
                    "synth_profiles_regen_hq",
                    "/storage4/multimodal_memorization/ReGen/profiles/jsonl",
                    8,
                ),
                # The 10M build (2026-09-03): nine-country staging set and the delivered subset.
                (
                    "synth_profiles_10m",
                    "/data2/bartekmarek/PII_screp/synth_profiles_10m/jsonl",
                    32,
                ),
                (
                    "synth_profiles_10m_hq",
                    "/storage4/scronion/dataset_full/profiles/jsonl",
                    16,
                ),
            )
        },
        # Mockaroo's Generate API output, the third-party generator compared against `src/edit_regen/datagen/synth_profiles`.
        "mockaroo_profiles": DatasetSpec(
            dataset_id="mockaroo_profiles",
            adapter="mockaroo",
            taxonomy_key="mockaroo_profiles",
            adapter_kwargs=MappingProxyType({"name": "mockaroo_profiles"}),
            has_text=False,
            has_offsets=False,
            filter_policy=NULL_FIELD,
            default_shards=32,
        ),
        # The cleaned Mockaroo export re-graded; its `region` column counts as a stated region.
        **{
            name: DatasetSpec(
                dataset_id=name,
                adapter="profiles",
                taxonomy_key=name,
                adapter_kwargs=MappingProxyType(
                    {
                        "path": path,
                        "name": name,
                        "language": "en",
                        "fields": (
                            *(f for f in MOCKAROO_EXPORT_FIELDS if f not in {*MOCKAROO_DROPPED_AT_ENRICHMENT, *MOCKAROO_ENRICHED_FIELDS}),
                            *MOCKAROO_ENRICHED_FIELDS,
                        ),
                    }
                ),
                has_text=False,
                has_offsets=False,
                filter_policy=NULL_FIELD,
                default_shards=16,
            )
            for name, path in (
                ("mockaroo_profiles_hq", "/storage4/multimodal_memorization/ReGen/mockaroo_profiles/jsonl"),
                # The copy re-enriched against the 10M build (2026-09-03).
                ("mockaroo_profiles_10m_hq", "/storage4/scronion/dataset_full/mockaroo_profiles/jsonl"),
            )
        },
        "openpii_upstream": DatasetSpec(
            dataset_id="openpii_upstream",
            adapter="openpii_upstream",
            taxonomy_key="openpii_upstream",
            default_shards=32,
        ),
        "privasis_zero": DatasetSpec(
            dataset_id="privasis_zero",
            adapter="privasis_zero",
            taxonomy_key="privasis_zero",
            has_text=False,
            has_offsets=False,
            filter_policy=NULL_FIELD,
            default_shards=4,
        ),
        "nemotron": DatasetSpec(
            dataset_id="nemotron",
            adapter="nemotron",
            taxonomy_key="nemotron",
            default_shards=2,
        ),
        "gretel": DatasetSpec(
            dataset_id="gretel",
            adapter="gretel",
            taxonomy_key="gretel",
            has_offsets=False,
        ),
        "typica_fr": DatasetSpec(
            dataset_id="typica_fr", adapter="typica_fr", taxonomy_key="typica_fr"
        ),
        "roberta_synth": DatasetSpec(
            dataset_id="roberta_synth",
            adapter="roberta_synth",
            taxonomy_key="roberta_synth",
        ),
    }
)


def list_datasets() -> tuple[str, ...]:
    return tuple(sorted(SPEC_BY_DATASET))


def get_spec(dataset_id: str) -> DatasetSpec:
    spec = SPEC_BY_DATASET.get(dataset_id)
    if spec is None:
        raise KeyError(f"unknown dataset {dataset_id!r}; choose from {list_datasets()}")
    return spec
