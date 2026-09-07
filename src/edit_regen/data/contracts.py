"""Shared, model-independent contracts for Edit ReGen data pipelines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NotRequired, TypedDict


PROFILE_KEYS = (
    "age",
    "blood_type",
    "citizenship",
    "email",
    "ethnicity",
    "first_name",
    "income_class",
    "native_language",
    "phone_number",
    "sex",
    "user_handle",
    "passport_number",
    "id_number",
    "id_type",
    "url",
    "marital_status",
    "morality_level",
    "last_name",
    "date",
    "date_of_birth",
)
PROFILE_SERIALIZATION = "plain-key-value-v1"
PROFILE_TOKEN_ROLE_OTHER = 0
PROFILE_TOKEN_ROLE_KEY = 1
PROFILE_TOKEN_ROLE_VALUE = 2
PROFILE_NO_FIELD_ID = -1

TARGET_PROFILE_FIELDS = (
    "name",
    "email",
    "phone_number",
    "ip_address",
    "credit_card_number",
    "sex",
)
TARGET_PROFILE_SERIALIZATION = "regen-target-profile-v1"


@dataclass(frozen=True)
class ProfileSchema:
    """One named profile field vocabulary and the grammar it renders under.

    ``keys`` is ordered: a field's position is its ``profile_field_ids`` value,
    and the renderer emits fields in exactly this order, so the order is part
    of the cache contract and must never be permuted in place.
    """

    name: str
    keys: tuple[str, ...]
    serialization: str = PROFILE_SERIALIZATION

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a profile schema needs a non-empty name")
        if not self.keys:
            raise ValueError(f"profile schema {self.name!r} has no fields")
        if len(set(self.keys)) != len(self.keys):
            raise ValueError(f"profile schema {self.name!r} has duplicate fields")
        # Field ids are cached as int8 and -1 marks "no field", so the
        # vocabulary has to stay inside the positive half of that range.
        if len(self.keys) > 127:
            raise ValueError(
                f"profile schema {self.name!r} has {len(self.keys)} fields; "
                "profile_field_ids is int8 and holds at most 127"
            )


PRIVASIS_PROFILE_SCHEMA = ProfileSchema("privasis-v1", PROFILE_KEYS)

# The unified 10.67M-profile pool at /storage4/scronion/dataset_training. Its
# parquet carries two further columns that are deliberately not serialized:
# `profile_id` (kept as the cache's source_id) and `source`, which is constant
# within a subset and would hand the model its provenance for free.
TEN_M_PROFILE_KEYS = (
    "region",
    "sex",
    "given_name",
    "last_name",
    "username",
    "email",
    "url",
    "employer",
    "occupation",
    "date_of_birth",
    "age",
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
    "mac_address",
)
TEN_M_PROFILE_SCHEMA = ProfileSchema("10m-profiles-v1", TEN_M_PROFILE_KEYS)

# Fields whose values are near-random identifier strings rather than natural
# language or a small category set. Token accuracy alone cannot tell a decoder
# that varies its guesses from one that emits a single memorized string, so
# these are the fields the diversity and format-validity tables score.
TEN_M_IDENTIFIER_FIELDS = (
    "username",
    "email",
    "date_of_birth",
    "postcode",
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
    "mac_address",
)

PROFILE_SCHEMAS: dict[str, ProfileSchema] = {
    schema.name: schema
    for schema in (PRIVASIS_PROFILE_SCHEMA, TEN_M_PROFILE_SCHEMA)
}


def profile_schema(name: str) -> ProfileSchema:
    """Look up a registered profile schema by name."""
    try:
        return PROFILE_SCHEMAS[name]
    except KeyError:
        known = ", ".join(sorted(PROFILE_SCHEMAS))
        raise KeyError(
            f"Unknown profile schema {name!r}; known schemas: {known}"
        ) from None


def resolve_profile_keys(dataset: object) -> tuple[str, ...]:
    """Return the profile field names a dataset was built against.

    Walks ``ConcatDataset`` children and ``Subset`` wrappers so a run over several
    profile caches is checked for agreement rather than silently reporting one
    child's field names for all of them. Datasets that predate the schema
    attribute fall back to the Privasis vocabulary, which is what they encode.
    """
    found: list[tuple[str, ...]] = []
    pending = [dataset]
    while pending:
        current = pending.pop()
        children = getattr(current, "datasets", None)
        if children is not None:
            pending.extend(children)
            continue
        wrapped = getattr(current, "dataset", None)
        if wrapped is not None:
            pending.append(wrapped)
            continue
        keys = getattr(current, "profile_keys", None)
        if keys is not None:
            found.append(tuple(str(key) for key in keys))
    if not found:
        return tuple(PROFILE_KEYS)
    distinct = set(found)
    if len(distinct) > 1:
        raise ValueError(
            "Configured profile datasets disagree on their field vocabulary: "
            f"{sorted(distinct)}"
        )
    return found[0]


def validate_profile_keys(keys: Sequence[str]) -> tuple[str, ...]:
    """Normalize and check a caller-supplied field vocabulary."""
    normalized = tuple(str(key) for key in keys)
    # Reuse the dataclass invariants rather than restating them here.
    ProfileSchema("adhoc", normalized)
    return normalized


class TextSample(TypedDict):
    input_ids: list[int]


class ReGenSample(TextSample):
    labels: list[int]
    pii_positions: dict[str, list[int]]
    user_id: NotRequired[str]
    label_user_id: NotRequired[str]


class ProfileSample(TextSample):
    profile_token_roles: list[int]
    profile_field_ids: list[int]
    encoder_input_ids: NotRequired[list[int]]
    encoder_attention_mask: NotRequired[list[int]]


class ProfileConditionedReGenSample(ReGenSample):
    encoder_input_ids: list[int]
    encoder_attention_mask: list[int]


__all__ = [
    "PRIVASIS_PROFILE_SCHEMA",
    "PROFILE_KEYS",
    "PROFILE_NO_FIELD_ID",
    "PROFILE_SCHEMAS",
    "PROFILE_SERIALIZATION",
    "PROFILE_TOKEN_ROLE_KEY",
    "PROFILE_TOKEN_ROLE_OTHER",
    "PROFILE_TOKEN_ROLE_VALUE",
    "TARGET_PROFILE_FIELDS",
    "TARGET_PROFILE_SERIALIZATION",
    "TEN_M_IDENTIFIER_FIELDS",
    "TEN_M_PROFILE_KEYS",
    "TEN_M_PROFILE_SCHEMA",
    "ProfileConditionedReGenSample",
    "ProfileSample",
    "ProfileSchema",
    "ReGenSample",
    "TextSample",
    "profile_schema",
    "resolve_profile_keys",
    "validate_profile_keys",
]
