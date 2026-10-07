"""Shared, model-independent contracts for Edit ReGen data pipelines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
# The same grammar without the space after the colon. Qwen3 has no `" <digit>"`
# token, so in `cvv: 123` that space cannot merge into the value and costs a
# token of its own -- 11.6 tokens/profile over the 10M pool, 12.6 with the
# knock-on merges, ~4% of a ~300-token profile, for no loss of information.
#
# The space after the semicolon is deliberately kept. It saves only 1.0 more
# token, and `"; "` occurs in no value of the 10M pool (0 of 368,000 rows
# scanned) while a bare `";"` does (the corrupt Mockaroo name `L;urette`), so
# `"; "` is what keeps the rendered text unambiguously splittable back into
# fields. `":"` stays safe because a segment is split at its first colon and
# keys hold none, so values that contain one (URLs, MACs, some phone numbers)
# still round trip.
PROFILE_SERIALIZATION_COMPACT = "plain-key-value-v2"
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
class ProfileGrammar:
    """The two delimiters one named serialization renders and parses with.

    Every producer and consumer of the rendered text -- the renderer, the
    generated-text parser, the format-loss framing, the report tables -- reads
    its delimiters from here, so a grammar cannot be changed in one place and
    missed in another.
    """

    name: str
    pair: str
    field: str

    def render(self, entries: Sequence[tuple[str, str]]) -> str:
        return self.field.join(f"{key}{self.pair}{value}" for key, value in entries)


PROFILE_GRAMMARS: dict[str, ProfileGrammar] = {
    PROFILE_SERIALIZATION: ProfileGrammar(PROFILE_SERIALIZATION, ": ", "; "),
    PROFILE_SERIALIZATION_COMPACT: ProfileGrammar(
        PROFILE_SERIALIZATION_COMPACT, ":", "; "
    ),
}


def profile_grammar(name: str) -> ProfileGrammar:
    """Look up a registered serialization's delimiters by name."""
    try:
        return PROFILE_GRAMMARS[name]
    except KeyError:
        known = ", ".join(sorted(PROFILE_GRAMMARS))
        raise KeyError(
            f"Unknown profile serialization {name!r}; known: {known}"
        ) from None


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
        # Raises for an unregistered name, so a schema cannot name a grammar
        # that no renderer or parser knows how to produce.
        profile_grammar(self.serialization)

    @property
    def grammar(self) -> ProfileGrammar:
        return profile_grammar(self.serialization)


PRIVASIS_PROFILE_SCHEMA = ProfileSchema("privasis-v1", PROFILE_KEYS)

# The unified 10.67M-profile pool at /storage4/scronion/dataset_training. Its
# parquet carries two further columns that are deliberately not serialized:
# `profile_id` (kept as the cache's source_id) and `source`, which is constant
# within a subset and would hand the model its provenance for free.
#
# v2 (2026-09) dropped username, url, employer, occupation, iban and
# mac_address: the training view stopped exporting url, iban and mac_address,
# and the rest are deliberately out of scope. 21 fields remain.
TEN_M_PROFILE_KEYS = (
    "region",
    "sex",
    "given_name",
    "last_name",
    "email",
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
    "phone_number",
    "ip_address",
)
TEN_M_PROFILE_SCHEMA = ProfileSchema(
    "10m-profiles-v2", TEN_M_PROFILE_KEYS, PROFILE_SERIALIZATION_COMPACT
)
# The `benchmaxx` mixture (2026-10-07): the v2 training view at
# /storage4/scronion/dataset_training_v2 states six more fields, and
# /storage4/scronion/dataset_templates_v2 annotates them as placeholders. They
# are appended, so the first 21 field ids keep their meaning.
BENCHMAXX_PROFILE_KEYS = (
    *TEN_M_PROFILE_KEYS,
    "username",
    "url",
    "employer",
    "occupation",
    "generic_id",
    "iban",
)
BENCHMAXX_PROFILE_SCHEMA = ProfileSchema(
    "10m-profiles-v3-benchmaxx", BENCHMAXX_PROFILE_KEYS, PROFILE_SERIALIZATION_COMPACT
)

# Fields whose values are near-random identifier strings rather than natural
# language or a small category set. Token accuracy alone cannot tell a decoder
# that varies its guesses from one that emits a single memorized string, so
# these are the fields the diversity and format-validity tables score.
TEN_M_IDENTIFIER_FIELDS = (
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
    "phone_number",
    "ip_address",
)

# The PII taxonomy the corpora are annotated with (the `dataset_templates`
# placeholder types) -> the 10M profile field whose value replaces it. This is
# the one naming every producer and consumer speaks: the training templates
# render replacements from it, and every evaluation corpus maps its own labels
# (`TEL`, `PHONE_NUM`, `phone_number`) onto it before anything is scored or
# reported, so a per-type metric means the same thing on every task.
#
# `name` and `full_address` are composed from several fields (see
# `COMPOSED_FIELDS`); `street` and `building_number` are derived from one (see
# `DERIVED_FIELDS`). One taxonomy type is deliberately absent: a `DATE` is a
# birth date only when the surrounding text says so. PII outside this map is
# copy supervision in training and a copy target in evaluation.
PII_TAXONOMY_FIELDS: dict[str, str] = {
    "FULL_NAME": "name",
    "GIVEN_NAME": "given_name",
    "SURNAME": "last_name",
    "EMAIL": "email",
    "PHONE": "phone_number",
    "ADDRESS": "full_address",
    # The pool's `address` is `street, number` / `number street`, i.e. a street
    # and a building number written together. Both halves are targeted
    # separately, parsed out of `address` at render time
    # (`profiles.pool.split_address`): an upstream corpus annotates the street
    # without its number four times out of five, and merging the two into one
    # `<ADDRESS_STREET>` taught the gate that a street always carries a digit.
    "ADDRESS_STREET": "street",
    "ADDRESS_BUILDINGNUM": "building_number",
    "ADDRESS_CITY": "city",
    "ADDRESS_STATE": "state",
    "ADDRESS_ZIPCODE": "postcode",
    "ADDRESS_COUNTRY": "country",
    "DOB": "date_of_birth",
    "CREDIT_CARD": "credit_card_number",
    "DRIVER_LICENSE": "driver_license",
    "TAX_ID": "tax_id",
    "NATIONAL_ID": "national_id",
    "PASSPORT": "passport",
    # Left verbatim by the template build (`kept_pii`) but still replaced: the
    # subject's own age, sex and IP address come from the profile like the rest.
    "AGE": "age",
    "SEX": "sex",
    "IP_ADDRESS": "ip_address",
}
# The `benchmaxx` mixture's taxonomy: the eight types v2 templates promoted out
# of `kept_pii`, minus ORGANIZATION, which stays copy as the v2 README
# suggests. A benchmaxx run trains and is evaluated under it (`MIXTURES`).
BENCHMAXX_TAXONOMY_FIELDS: dict[str, str] = {
    **PII_TAXONOMY_FIELDS,
    "USERNAME": "username",
    "URL": "url",
    "OCCUPATION": "occupation",
    "EMPLOYER": "employer",
    "GENERIC_ID": "generic_id",
    "ACCOUNT_NUMBER": "iban",
    "IBAN": "iban",
}


@dataclass(frozen=True)
class Mixture:
    """What a model is trained on: the profile it reads and the PII it rewrites.

    A run names one (``data.mixture``), and everything that decides what an
    edit is follows it: the template build renders its taxonomy's types from
    its schema's fields, and every evaluation benchmark scores those types as
    edits and conditions on a profile in that schema. A benchmark scored under
    another mixture's taxonomy would call the model's own edits off-target.
    """

    name: str
    schema: ProfileSchema
    taxonomy: Mapping[str, str]


DEFAULT_MIXTURE = "v7"
MIXTURES: dict[str, Mixture] = {
    mixture.name: mixture
    for mixture in (
        Mixture(DEFAULT_MIXTURE, TEN_M_PROFILE_SCHEMA, PII_TAXONOMY_FIELDS),
        Mixture("benchmaxx", BENCHMAXX_PROFILE_SCHEMA, BENCHMAXX_TAXONOMY_FIELDS),
    )
}


def mixture(name: str) -> Mixture:
    """Look up a registered mixture by name."""
    try:
        return MIXTURES[name]
    except KeyError:
        raise KeyError(f"Unknown mixture {name!r}; known: {sorted(MIXTURES)}") from None


# Values that are composed from several profile fields rather than read from
# one. A corpus annotating a composed type needs every field listed here.
COMPOSED_FIELDS: dict[str, tuple[str, ...]] = {
    "name": ("given_name", "last_name"),
    "full_address": ("address", "city", "country"),
}
# Values parsed out of one profile field rather than stated by the schema. The
# 21-key vocabulary is unchanged -- the pool, its caches, the hub export and
# the profile LM never see these names -- so a slot of a derived
# type asks the row for nothing but the field it is cut from.
#
# `street_line` is not a taxonomy type: it is how `templates.ADDRESS_SHAPES`
# writes a street and its number together, region-correctly, inside a composed
# `full_address`.
DERIVED_FIELDS: dict[str, tuple[str, ...]] = {
    "street": ("address",),
    "building_number": ("address",),
    "street_line": ("address",),
}


def source_fields(field: str) -> tuple[str, ...]:
    """The profile fields a rendered value is built from.

    A schema field stands for itself; a composed or derived one names the
    fields a row has to state for it to be renderable. Every caller that asks
    "what must this profile carry" -- the template build's draw conditions and
    the evaluation datasets' -- reads this, so a field cannot be composed in
    one place and required in another.
    """
    return COMPOSED_FIELDS.get(field) or DERIVED_FIELDS.get(field) or (field,)


# Every type the annotation can carry, replaced or kept.
PII_TAXONOMY: tuple[str, ...] = (
    *PII_TAXONOMY_FIELDS,
    "DATE",
)

PROFILE_SCHEMAS: dict[str, ProfileSchema] = {
    schema.name: schema
    for schema in (PRIVASIS_PROFILE_SCHEMA, TEN_M_PROFILE_SCHEMA, BENCHMAXX_PROFILE_SCHEMA)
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


def grammar_for_keys(keys: Sequence[str]) -> ProfileGrammar:
    """Return the grammar the schema owning ``keys`` renders under.

    A field vocabulary determines its grammar, so every producer and consumer
    of rendered text can recover the delimiters from the field names it already
    carries instead of threading a serialization name through every call. An
    unregistered vocabulary (ad-hoc test tuples, subsets of a schema) falls
    back to the original spaced grammar, which is what those callers encode.
    """
    normalized = tuple(str(key) for key in keys)
    for schema in PROFILE_SCHEMAS.values():
        if schema.keys == normalized:
            return schema.grammar
    return profile_grammar(PROFILE_SERIALIZATION)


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


__all__ = [
    "BENCHMAXX_PROFILE_KEYS",
    "BENCHMAXX_PROFILE_SCHEMA",
    "BENCHMAXX_TAXONOMY_FIELDS",
    "COMPOSED_FIELDS",
    "DEFAULT_MIXTURE",
    "DERIVED_FIELDS",
    "MIXTURES",
    "Mixture",
    "PII_TAXONOMY",
    "PII_TAXONOMY_FIELDS",
    "PRIVASIS_PROFILE_SCHEMA",
    "PROFILE_KEYS",
    "PROFILE_NO_FIELD_ID",
    "PROFILE_SCHEMAS",
    "PROFILE_GRAMMARS",
    "PROFILE_SERIALIZATION",
    "PROFILE_SERIALIZATION_COMPACT",
    "PROFILE_TOKEN_ROLE_KEY",
    "PROFILE_TOKEN_ROLE_OTHER",
    "PROFILE_TOKEN_ROLE_VALUE",
    "TARGET_PROFILE_FIELDS",
    "TARGET_PROFILE_SERIALIZATION",
    "TEN_M_IDENTIFIER_FIELDS",
    "TEN_M_PROFILE_KEYS",
    "TEN_M_PROFILE_SCHEMA",
    "ProfileGrammar",
    "ProfileSchema",
    "ReGenSample",
    "TextSample",
    "grammar_for_keys",
    "mixture",
    "profile_grammar",
    "profile_schema",
    "resolve_profile_keys",
    "source_fields",
    "validate_profile_keys",
]
