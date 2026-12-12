"""The table of runnable datasets: what to read, how to read it, and how it may be filtered."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from ..common.paths import DATASETS_DIR, QUALITY_ROOT

QUALITY_SUBDIR = "quality"
FILTERED_SUBDIR = "filtered"
SHARD_SUFFIX_BY_KIND = MappingProxyType({"verdicts": "jsonl", "findings": "jsonl", "report": "json"})
# The per-span verdict shards a `validate` run leaves in a dataset's quality directory.
VERDICT_GLOB = "verdicts.shard-*.jsonl"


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

    adapter: str
    taxonomy_key: str
    adapter_kwargs: Mapping[str, object] = field(default_factory=dict)
    has_text: bool = True
    filter_policy: str = DROP_SPAN

    @property
    def run_sweep(self) -> bool:
        """The unannotated-PII sweep only means anything where there is text to sweep."""
        return self.has_text


# The PII columns of a `src/datagen/synth_profiles` record, in schema order. Owned here and consumed by the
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

# The Mockaroo columns that survive `src/datagen/pii_quality/mockaroo_export.py` (`zipcode` is dropped).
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
                adapter="profiles",
                taxonomy_key="profiles",
                adapter_kwargs=MappingProxyType(
                    {"path": f"data/profiles/{stem}.jsonl", "name": f"profiles_{stem}"}
                ),
                has_text=False,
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
                adapter="profiles",
                taxonomy_key="profiles",
                adapter_kwargs=MappingProxyType({"path": path, "name": name, **kwargs}),
                has_text=False,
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
        # Generated identities from `src/datagen/synth_profiles`, the control the harvested sets are compared against.
        **{
            name: DatasetSpec(
                adapter="profiles",
                taxonomy_key=name,
                adapter_kwargs=MappingProxyType(
                    {"path": path, "name": name, "fields": SYNTH_PROFILE_FIELDS}
                ),
                has_text=False,
                filter_policy=NULL_FIELD,
            )
            for name, path in (
                ("synth_profiles", str(QUALITY_ROOT / "synth_profiles" / "jsonl")),
                ("synth_profiles_sample", str(QUALITY_ROOT / "synth_profiles" / "sample.jsonl")),
                # The PII-RADAR build: the staging set and the fully-verified subset that is delivered.
                ("synth_profiles_radar", str(QUALITY_ROOT / "synth_profiles_radar" / "jsonl")),
                ("synth_profiles_radar_hq", "/storage4/multimodal_memorization/PII-RADAR/profiles/jsonl"),
                # The 10M build (2026-09-03): nine-country staging set and the delivered subset.
                ("synth_profiles_10m", str(QUALITY_ROOT / "synth_profiles_10m" / "jsonl")),
                ("synth_profiles_10m_hq", str(DATASETS_DIR / "dataset_full" / "profiles" / "jsonl")),
            )
        },
        # Mockaroo's Generate API output, the third-party generator compared against `src/datagen/synth_profiles`.
        "mockaroo_profiles": DatasetSpec(
            adapter="mockaroo",
            taxonomy_key="mockaroo_profiles",
            adapter_kwargs=MappingProxyType({"name": "mockaroo_profiles"}),
            has_text=False,
            filter_policy=NULL_FIELD,
        ),
        # The cleaned Mockaroo export re-graded; its `region` column counts as a stated region.
        **{
            name: DatasetSpec(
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
                filter_policy=NULL_FIELD,
            )
            for name, path in (
                ("mockaroo_profiles_hq", "/storage4/multimodal_memorization/PII-RADAR/mockaroo_profiles/jsonl"),
                # The copy re-enriched against the 10M build (2026-09-03).
                ("mockaroo_profiles_10m_hq", str(DATASETS_DIR / "dataset_full" / "mockaroo_profiles" / "jsonl")),
            )
        },
        "openpii_upstream": DatasetSpec(adapter="openpii_upstream", taxonomy_key="openpii_upstream"),
        "privasis_zero": DatasetSpec(
            adapter="privasis_zero",
            taxonomy_key="privasis_zero",
            has_text=False,
            filter_policy=NULL_FIELD,
        ),
        "nemotron": DatasetSpec(adapter="nemotron", taxonomy_key="nemotron"),
        "gretel": DatasetSpec(adapter="gretel", taxonomy_key="gretel"),
        "typica_fr": DatasetSpec(adapter="typica_fr", taxonomy_key="typica_fr"),
        "roberta_synth": DatasetSpec(adapter="roberta_synth", taxonomy_key="roberta_synth"),
    }
)


def list_datasets() -> tuple[str, ...]:
    return tuple(sorted(SPEC_BY_DATASET))


def get_spec(dataset_id: str) -> DatasetSpec:
    spec = SPEC_BY_DATASET.get(dataset_id)
    if spec is None:
        raise KeyError(f"unknown dataset {dataset_id!r}; choose from {list_datasets()}")
    return spec
