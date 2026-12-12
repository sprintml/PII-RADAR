"""Order personas: person k of a template holds the k-th distinct value of every profile field.

A K-profile ReGen is trained to fill the k-th distinct value of each field from its k-th profile. Two different values
of one field then always come from two different profiles (phone a -> a', phone b -> b'), one value comes from one
profile wherever and however it is spelled, and the model has only the order to learn. Who owns which value is not
modeled (decision of 2026-10-07): the second e-mail and the second name both come from profile 2 whether or not the
source text gives them to one person. K, the `persons` of a template, is its largest k.

A span's field is the profile field the template cache build renders it from (`contracts.PII_TAXONOMY_FIELDS`, the
promoted types' fields below, and the two reading rules of `src.edit_regen.data.templates.span_rules`, which that
build's `planning.mapped_field` applies too):
- an ADDRESS of at most two words and no digit is a city;
- a DATE is a birth date only after a birth cue in the document's language; any other DATE is copied and has no person;
- kept AGE, SEX/GENDER and IP values are fields when regen_train rewrites them (an age of digits, a sex of letters).

Values are compared by their `value_ids.value_keys`, so the spellings of one value share a rank. The three name types
rank together by person cluster (`value_ids.cluster_names`); a name part contained in two clusters (`Smith` beside
`John Smith` and `Jane Smith`) takes the rank of the cluster mentioned first, so it adds no person.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

from ...data.templates.span_rules import address_subpart_is_city, birth_cue, has_birth_cue
from ..benchmarks.persons import fold_value
from .render import TemplateRow
from .types import (
    ACCOUNT_NUMBER,
    ADDRESS,
    ADDRESS_BUILDINGNUM,
    ADDRESS_CITY,
    ADDRESS_COUNTRY,
    ADDRESS_STATE,
    ADDRESS_STREET,
    ADDRESS_ZIPCODE,
    CREDIT_CARD,
    DATE,
    DOB,
    DRIVER_LICENSE,
    EMAIL,
    EMPLOYER,
    FULL_NAME,
    GENERIC_ID,
    GIVEN_NAME,
    IBAN,
    KEPT_ORGANIZATION,
    NAME_TYPE_SET,
    NATIONAL_ID,
    OCCUPATION,
    PASSPORT,
    PHONE,
    SURNAME,
    TAX_ID,
    URL,
    USERNAME,
    placeholder,
)
from .value_ids import NameClusters, cluster_names, value_keys

PERSONA_FIELD = "persona"
PERSONS_COLUMN = "persons"
# A span or kept value no profile field renders (an event date, a verbatim nationality) belongs to no person.
NO_PERSON = 0
NAME_GROUP = "name"
CITY_FIELD = "city"
DOB_FIELD = "date_of_birth"
AGE_FIELD = "age"
SEX_FIELD = "sex"
IP_FIELD = "ip_address"
REGEN_TRAIN_COMMIT = "2bb0023"

# regen_train `contracts.PII_TAXONOMY_FIELDS` without its kept types: the v1 placeholder types and their fields.
FIELD_BY_TYPE_V1: Mapping[str, str] = MappingProxyType(
    {
        FULL_NAME: "name",
        GIVEN_NAME: "given_name",
        SURNAME: "last_name",
        EMAIL: "email",
        PHONE: "phone_number",
        ADDRESS: "full_address",
        ADDRESS_STREET: "street",
        ADDRESS_BUILDINGNUM: "building_number",
        ADDRESS_CITY: CITY_FIELD,
        ADDRESS_STATE: "state",
        ADDRESS_ZIPCODE: "postcode",
        ADDRESS_COUNTRY: "country",
        DOB: DOB_FIELD,
        CREDIT_CARD: "credit_card_number",
        DRIVER_LICENSE: "driver_license",
        TAX_ID: "tax_id",
        NATIONAL_ID: "national_id",
        PASSPORT: "passport",
    }
)
# The promoted types beyond the v1 types and their fields, as regen_train rendered them at 2bb0023.
# ORGANIZATION is left out, so an organization is copied and adds no person.
FIELD_BY_PROMOTED_TYPE: Mapping[str, str] = MappingProxyType(
    {
        USERNAME: "username",
        URL: "url",
        OCCUPATION: "occupation",
        EMPLOYER: "employer",
        GENERIC_ID: "generic_id",
        ACCOUNT_NUMBER: "iban",
        IBAN: "iban",
    }
)
FIELD_BY_TYPE_EXTENDED: Mapping[str, str] = MappingProxyType({**FIELD_BY_TYPE_V1, **FIELD_BY_PROMOTED_TYPE})
# regen_train `planning.KEPT_FIELDS`: kept labels it rewrites from the profile, keyed by the label each corpus writes.
FIELD_BY_KEPT_LABEL: Mapping[str, str] = MappingProxyType(
    {"AGE": AGE_FIELD, "SEX": SEX_FIELD, "GENDER": SEX_FIELD, "IP_ADDRESS": IP_FIELD, "IPV4": IP_FIELD}
)
NAME_FIELDS = frozenset(FIELD_BY_TYPE_V1[type_name] for type_name in NAME_TYPE_SET)
# OpenPII writes a person's sex (`SEX` M) and gender identity (`GENDER` Two-spirit) side by side, and regen_train
# renders both from the one `sex` field: they rank apart, so a gender identity next to a sex adds no person.
GENDER_LABEL = "GENDER"
GENDER_GROUP = "gender"
# One sex spelled as a letter and as a word (`M`, `Male`) is one value.
SEX_CLASS_BY_WORD: Mapping[str, str] = MappingProxyType(
    {
        **dict.fromkeys(("m", "male", "man", "masculine", "masculino", "masculin", "maschile", "maschio", "mannlich",
                         "man", "mezczyzna", "muz", "erkek", "nam"), "male"),
        **dict.fromkeys(("f", "female", "woman", "feminine", "femenino", "feminin", "femminile", "femmina", "weiblich",
                         "vrouw", "kobieta", "zena", "kadin", "nu"), "female"),
    }
)


def span_field(span: Mapping[str, Any], template: str, language: str | None,
               field_by_type: Mapping[str, str]) -> str | None:
    """The profile field one placeholder is rendered from, or None when regen_train copies its value."""
    type_name = str(span["type"])
    if type_name == DATE:
        return DOB_FIELD if has_birth_cue(template, int(span["start"]), int(span["end"]), birth_cue(language)) else None
    field = field_by_type.get(type_name)
    if type_name == ADDRESS and field is not None and address_subpart_is_city(str(span["value"])):
        return CITY_FIELD
    return field


def kept_field(kept: Mapping[str, Any]) -> str | None:
    """The profile field a kept value is rewritten from, or None when it is copy supervision."""
    field = FIELD_BY_KEPT_LABEL.get(str(kept["label"]))
    value = str(kept["value"])
    if field == AGE_FIELD:
        return field if value.isdigit() else None
    if field == SEX_FIELD:
        return field if value.replace("-", "").isalpha() else None
    return field if field is not None and value else None


def sex_key(value: str) -> str:
    folded = fold_value(value)
    return SEX_CLASS_BY_WORD.get(folded, folded)


def rank_group(field: str) -> str:
    """The field family whose distinct values are counted together: the three name fields are one person's name."""
    return NAME_GROUP if field in NAME_FIELDS else field


def _first_start_by_cluster(spans: Sequence[Mapping[str, Any]], clusters: NameClusters) -> dict[int, int]:
    first: dict[int, int] = {}
    for index, cluster in clusters.cluster_by_span.items():
        start = int(spans[index]["start"])
        first[cluster] = min(first.get(cluster, start), start)
    return first


def resolved_cluster(cluster: int, clusters: NameClusters, first_start: Mapping[int, int]) -> int:
    """An ambiguous name cluster resolved to the containing cluster mentioned first (recursively)."""
    while cluster in clusters.containers_by_cluster:
        cluster = min(clusters.containers_by_cluster[cluster], key=lambda container: (first_start[container], container))
    return cluster


@dataclass(frozen=True)
class OrderPersonas:
    """The order persona of every span and kept value (`NO_PERSON` without a field), the template's K, and how many
    distinct values each field group holds."""

    span_personas: tuple[int, ...]
    kept_personas: tuple[int, ...]
    values_by_group: Mapping[str, int]

    @property
    def persons(self) -> int:
        return max(self.values_by_group.values(), default=0)


def order_personas(row: TemplateRow, field_by_type: Mapping[str, str]) -> OrderPersonas:
    """Rank the distinct values of each field group by first appearance; a value's rank is its persona."""
    span_keys, kept_keys = value_keys(row)
    clusters = cluster_names(row.template, row.spans)
    first_start = _first_start_by_cluster(row.spans, clusters)
    items: list[tuple[int, int, int, str, tuple[object, ...]]] = []
    for index, span in enumerate(row.spans):
        field = span_field(span, row.template, row.language, field_by_type)
        if field is None:
            continue
        group = rank_group(field)
        if group == NAME_GROUP:
            key: tuple[object, ...] = (resolved_cluster(clusters.cluster_by_span[index], clusters, first_start),)
        else:
            key = span_keys[index][1:]
        items.append((int(span["start"]), 0, index, group, key))
    for index, kept in enumerate(row.kept_pii):
        field = kept_field(kept)
        if field is None:
            continue
        key = (sex_key(str(kept["value"])),) if field == SEX_FIELD else kept_keys[index][1:]
        group = GENDER_GROUP if kept["label"] == GENDER_LABEL else field
        items.append((int(kept["start"]), 1, index, group, key))
    rank_by_key: dict[tuple[object, ...], int] = {}
    values_by_group: Counter[str] = Counter()
    span_personas = [NO_PERSON] * len(row.spans)
    kept_personas = [NO_PERSON] * len(row.kept_pii)
    for _, is_kept, index, group, key in sorted(items, key=lambda item: item[:3]):
        rank = rank_by_key.get((group, *key))
        if rank is None:
            values_by_group[group] += 1
            rank = rank_by_key[(group, *key)] = values_by_group[group]
        (kept_personas if is_kept else span_personas)[index] = rank
    return OrderPersonas(tuple(span_personas), tuple(kept_personas), MappingProxyType(dict(values_by_group)))


def with_order_personas(row: TemplateRow, field_by_type: Mapping[str, str]) -> tuple[TemplateRow, OrderPersonas]:
    """The row with every `persona` replaced by its order persona."""
    personas = order_personas(row, field_by_type)
    return replace(
        row,
        spans=tuple({**span, PERSONA_FIELD: persona} for span, persona in zip(row.spans, personas.span_personas)),
        kept_pii=tuple({**kept, PERSONA_FIELD: persona} for kept, persona in zip(row.kept_pii, personas.kept_personas)),
    ), personas


def revert_types(row: TemplateRow, types: frozenset[str], kept_label: Callable[[Mapping[str, Any]], str]) -> TemplateRow:
    """The row with every placeholder of `types` written back verbatim and listed in `kept_pii` under `kept_label`,
    as the v1 build kept those values; all other offsets shift by the length difference."""
    items = sorted([(int(span["start"]), 0, span) for span in row.spans]
                   + [(int(kept["start"]), 1, kept) for kept in row.kept_pii], key=lambda item: item[:2])
    pieces: list[str] = []
    spans: list[dict[str, object]] = []
    kept_pii: list[dict[str, object]] = []
    cursor = shift = 0
    for start, is_kept, item in items:
        end = int(item["end"])
        pieces.append(row.template[cursor:start])
        if not is_kept and item["type"] in types:
            value = str(item["value"])
            pieces.append(value)
            kept_pii.append({"start": start + shift, "end": start + shift + len(value), "label": kept_label(item),
                             "value": value, **{name: item[name] for name in item
                                                if name not in ("start", "end", "type", "source_label", "value")}})
            shift += len(value) - (end - start)
        else:
            pieces.append(row.template[start:end])
            moved = {**item, "start": start + shift, "end": end + shift}
            (kept_pii if is_kept else spans).append(moved)
        cursor = end
    pieces.append(row.template[cursor:])
    return replace(row, template="".join(pieces), spans=tuple(spans), kept_pii=tuple(kept_pii))


def promoted_kept_label(span: Mapping[str, Any]) -> str:
    """The v1 kept label of a promoted placeholder when its key does not say: EMPLOYER was ORGANIZATION, the other
    promoted types share their kept label's name."""
    return KEPT_ORGANIZATION if span["type"] == EMPLOYER else str(span["type"])


def check_placeholders(row: TemplateRow) -> list[str]:
    """Problems with a row's offsets: every span must sit on its placeholder and every kept value on its text."""
    problems = [f"span {span} is not on its placeholder" for span in row.spans
                if row.template[int(span["start"]):int(span["end"])] != placeholder(str(span["type"]))]
    problems += [f"kept {kept} is not on its value" for kept in row.kept_pii
                 if row.template[int(kept["start"]):int(kept["end"])] != kept["value"]]
    return problems
