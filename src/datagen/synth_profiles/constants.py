"""Schema, field ordering and provenance vocabulary for the synthetic profile set.

The field list is `pii_quality.datasets`' own (and `pii_quality.taxonomy` grades each field), so the
Parquet schema, the JSONL writer and the self-check iterate the same tuple the validator grades.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

from ..pii_quality.datasets import SYNTH_PROFILE_FIELDS

DATASET_ID = "synth_profiles"

DEFAULT_OUT_ROOT = Path("/data2/bartekmarek/PII_screp/synth_profiles")
DEFAULT_PACK_DIR = DEFAULT_OUT_ROOT / "pack"

# The character classes identifiers, IBANs and card codes are spelled in.
DIGITS = "0123456789"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALNUM = DIGITS + UPPER

# Bookkeeping columns; they locate a record and are never validated as PII.
META_FIELDS = ("profile_id", "region", "language", "script", "locale", "tier")

# PII columns in schema order; `_canonical` twins exist for `render.VARIANT_FIELDS`.
PII_FIELDS = SYNTH_PROFILE_FIELDS

# Fields whose value must be distinct across the whole set; each is an injective decode of a permuted index.
UNIQUE_FIELDS = (
    "email", "username", "phone_number", "credit_card_number", "iban", "national_id", "tax_id",
    "ip_address",
)

# Provenance codes: every field records which authority produced it.
PROVENANCE_CHECKSUM = "checksum"  # a stdnum module validated it: "checksum:pl.pesel"
PROVENANCE_PATTERN = "pattern"  # matched the documented national format: "pattern:PL"
PROVENANCE_FORMAT_ONLY = "format_only"  # shape-valid, no authority exists to say more
PROVENANCE_REGISTRY = "geonames"  # taken verbatim from a real registry row
PROVENANCE_NAME_REGISTRY = "name_registry"  # an official name register with bearer counts: "name_registry:pl_pesel"
PROVENANCE_NAME_CURATED = "curated"  # a hand-curated locale list (Faker): "curated:faker_de_DE"
PROVENANCE_NAMES = "names_dataset"  # the rank-capped names-dataset fallback, which the gazetteer was also built from
# Only these vouch for a name; `names_dataset` shares its source with the gazetteer, so a hit there proves nothing.
NAME_AUTHORITIES = frozenset({PROVENANCE_NAME_REGISTRY, PROVENANCE_NAME_CURATED})

# The fallback keeps only the head of the names-dataset ranking, drawn Zipf-weighted; the tail is where the
# Facebook-derived dump holds business names, joint accounts, misspellings and wrong-script entries.
MAX_FALLBACK_GIVEN_RANK = 500
MAX_FALLBACK_FAMILY_RANK = 1500
# Registries list every spelling with two or more bearers; below these floors the tail is foreign registrations
# and misspellings rather than names of the country.
MIN_REGISTRY_GIVEN_COUNT = 100
MIN_REGISTRY_FAMILY_COUNT = 50
# A pool smaller than this cannot support a country; a source that ends below it is skipped for the next.
MIN_NAME_POOL = 32
PROVENANCE_ARITHMETIC = "arithmetic"  # Luhn, mod-97, and the like
PROVENANCE_PHONENUMBERS = "phonenumbers"  # a number decoded from a prefix `phonenumbers` proved total: "phonenumbers:PL"
PROVENANCE_SYNTHETIC = "synthetic"  # no authority applies (IP, MAC, CVV)
PROVENANCE_ABSENT = "absent"  # deliberately null; the reason follows the colon

TIER_A = "A"
TIER_B = "B"
TIER_C = "C"

# Share of records per tier; Tier A is nearly fully machine-verified, so it is weighted up.
SHARE_BY_TIER = MappingProxyType({TIER_A: 0.55, TIER_B: 0.35, TIER_C: 0.10})

# Tier thresholds, measured on the prepared geo tables.
TIER_A_MIN_POSTCODES = 1000
TIER_B_MIN_POSTCODES = 100

DEFAULT_SEED = 0
DEFAULT_N_RECORDS = 10_000_000
DEFAULT_NUM_SHARDS = 512
# Ages are adult-only.
MIN_AGE = 18
MAX_AGE = 90
# The Privasis-Zero sex distribution (~60 / 39 / 1), used wherever a sex or a grammatical gender is drawn, so the
# sets built from sources with no usable gender stay comparable with the Privasis ones.
SEX_VALUES = ("female", "male", "non-binary")
SEX_WEIGHTS = (0.60, 0.39, 0.01)
