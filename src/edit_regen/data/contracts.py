"""Shared, model-independent contracts for Edit ReGen data pipelines."""

from __future__ import annotations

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
    "PROFILE_KEYS",
    "PROFILE_NO_FIELD_ID",
    "PROFILE_SERIALIZATION",
    "PROFILE_TOKEN_ROLE_KEY",
    "PROFILE_TOKEN_ROLE_OTHER",
    "PROFILE_TOKEN_ROLE_VALUE",
    "TARGET_PROFILE_FIELDS",
    "TARGET_PROFILE_SERIALIZATION",
    "ProfileConditionedReGenSample",
    "ProfileSample",
    "ReGenSample",
    "TextSample",
]
