"""Order personas: person k of a template holds the k-th distinct value of every profile field.

A K-profile PII-RADAR model is trained to fill the k-th distinct value of each field from its k-th profile. Two
different values of one field then always come from two different profiles (phone a -> a', phone b -> b'), one value
comes from one profile wherever and however it is spelled, and the model has only the order to learn. Who owns which
value is not modeled (decision of 2026-10-07). K, the `persons` of a template, is its largest k.

A span's field is the profile field the template cache build renders it from (`contracts.PII_TAXONOMY_FIELDS`, the
promoted types' fields below, and the two reading rules of `span_rules`, which that build's `planning.mapped_field`
applies too); kept AGE, SEX/GENDER and IP values are fields when radar_train rewrites them (an age of digits, a sex of
letters). Values are compared by their `value_ids.value_keys`, so the spellings of one value share a rank. The three
name types rank together by person cluster (`value_ids.cluster_names`); a name part contained in two clusters (`Smith`
beside `John Smith` and `Jane Smith`) takes the rank of the cluster mentioned first, so it adds no person.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any

from ..benchmarks.persons import fold_value
from .render import TemplateRow
from .span_rules import address_subpart_is_city, birth_cue, has_birth_cue
from .types import (ACCOUNT_NUMBER, ADDRESS, ADDRESS_BUILDINGNUM, ADDRESS_CITY, ADDRESS_COUNTRY, ADDRESS_STATE,
                    ADDRESS_STREET, ADDRESS_ZIPCODE, CREDIT_CARD, DATE, DOB, DRIVER_LICENSE, EMAIL, EMPLOYER, FULL_NAME,
                    GENERIC_ID, GIVEN_NAME, IBAN, NATIONAL_ID, OCCUPATION, PASSPORT, PHONE, SURNAME, TAX_ID, URL,
                    USERNAME)
from .value_ids import cluster_names, value_keys

PERSONS_COLUMN = "persons"
# A span or kept value no profile field renders (an event date, a verbatim nationality) belongs to no person.
NO_PERSON = 0
RADAR_TRAIN_COMMIT = "2bb0023"

# radar_train `contracts.PII_TAXONOMY_FIELDS` without its kept types: the v1 placeholder types and their fields.
FIELD_BY_TYPE_V1: Mapping[str, str] = MappingProxyType({
    FULL_NAME: "name", GIVEN_NAME: "given_name", SURNAME: "last_name", EMAIL: "email", PHONE: "phone_number",
    ADDRESS: "full_address", ADDRESS_STREET: "street", ADDRESS_BUILDINGNUM: "building_number", ADDRESS_CITY: "city",
    ADDRESS_STATE: "state", ADDRESS_ZIPCODE: "postcode", ADDRESS_COUNTRY: "country", DOB: "date_of_birth",
    CREDIT_CARD: "credit_card_number", DRIVER_LICENSE: "driver_license", TAX_ID: "tax_id",
    NATIONAL_ID: "national_id", PASSPORT: "passport",
})
# The promoted types beyond the v1 types and their fields, as radar_train rendered them at 2bb0023. ORGANIZATION is
# left out, so an organization is copied and adds no person.
FIELD_BY_PROMOTED_TYPE: Mapping[str, str] = MappingProxyType({
    USERNAME: "username", URL: "url", OCCUPATION: "occupation", EMPLOYER: "employer", GENERIC_ID: "generic_id",
    ACCOUNT_NUMBER: "iban", IBAN: "iban",
})
FIELD_BY_TYPE_EXTENDED: Mapping[str, str] = MappingProxyType({**FIELD_BY_TYPE_V1, **FIELD_BY_PROMOTED_TYPE})
# radar_train `planning.KEPT_FIELDS`: kept labels it rewrites from the profile, keyed by the label each corpus writes.
FIELD_BY_KEPT_LABEL: Mapping[str, str] = MappingProxyType(
    {"AGE": "age", "SEX": "sex", "GENDER": "sex", "IP_ADDRESS": "ip_address", "IPV4": "ip_address"}
)
# The three name fields are one person's name: their distinct values are counted together.
NAME_FIELDS = frozenset({"name", "given_name", "last_name"})
# OpenPII writes a person's sex (`SEX` M) and gender identity (`GENDER` Two-spirit) side by side, and radar_train
# renders both from the one `sex` field: they rank apart, so a gender identity next to a sex adds no person.
GENDER_LABEL = "GENDER"
# One sex spelled as a letter and as a word (`M`, `Male`) is one value.
SEX_CLASS_BY_WORD: Mapping[str, str] = MappingProxyType({
    **dict.fromkeys(("m", "male", "man", "masculine", "masculino", "masculin", "maschile", "maschio", "mannlich",
                     "man", "mezczyzna", "muz", "erkek", "nam"), "male"),
    **dict.fromkeys(("f", "female", "woman", "feminine", "femenino", "feminin", "femminile", "femmina", "weiblich",
                     "vrouw", "kobieta", "zena", "kadin", "nu"), "female"),
})


def span_field(span: Mapping[str, Any], template: str, language: str | None,
               field_by_type: Mapping[str, str]) -> str | None:
    """The profile field one placeholder is rendered from, or None when radar_train copies its value."""
    type_name = str(span["type"])
    if type_name == DATE:
        return "date_of_birth" if has_birth_cue(template, int(span["start"]), int(span["end"]),
                                                birth_cue(language)) else None
    field = field_by_type.get(type_name)
    if type_name == ADDRESS and field is not None and address_subpart_is_city(str(span["value"])):
        return "city"
    return field


def kept_field(kept: Mapping[str, Any]) -> str | None:
    """The profile field a kept value is rewritten from, or None when it is copy supervision."""
    field = FIELD_BY_KEPT_LABEL.get(str(kept["label"]))
    value = str(kept["value"])
    if field == "age":
        return field if value.isdigit() else None
    if field == "sex":
        return field if value.replace("-", "").isalpha() else None
    return field if field is not None and value else None


def with_order_personas(row: TemplateRow, field_by_type: Mapping[str, str]) -> tuple[TemplateRow, dict[str, int]]:
    """The row with every `persona` replaced by its order persona (`NO_PERSON` without a field), and how many distinct
    values each field group holds; K is the largest. Ranks count by first appearance within each group."""
    span_keys, kept_keys = value_keys(row)
    clusters = cluster_names(row.template, row.spans)
    first_start: dict[int, int] = {}
    for index, cluster in clusters.cluster_by_span.items():
        first_start[cluster] = min(first_start.get(cluster, int(row.spans[index]["start"])),
                                   int(row.spans[index]["start"]))
    items: list[tuple[int, int, int, str, tuple[object, ...]]] = []
    for index, span in enumerate(row.spans):
        field = span_field(span, row.template, row.language, field_by_type)
        if field is None:
            continue
        if field in NAME_FIELDS:
            # An ambiguous cluster takes the rank of the containing cluster mentioned first (recursively).
            cluster = clusters.cluster_by_span[index]
            while cluster in clusters.containers_by_cluster:
                cluster = min(clusters.containers_by_cluster[cluster], key=lambda c: (first_start[c], c))
            items.append((int(span["start"]), 0, index, "name", (cluster,)))
        else:
            items.append((int(span["start"]), 0, index, field, span_keys[index][1:]))
    for index, kept in enumerate(row.kept_pii):
        field = kept_field(kept)
        if field is None:
            continue
        folded = fold_value(str(kept["value"]))
        key = (SEX_CLASS_BY_WORD.get(folded, folded),) if field == "sex" else kept_keys[index][1:]
        items.append((int(kept["start"]), 1, index, "gender" if kept["label"] == GENDER_LABEL else field, key))
    rank_by_key: dict[tuple[object, ...], int] = {}
    values_by_group: Counter[str] = Counter()
    personas = ([NO_PERSON] * len(row.spans), [NO_PERSON] * len(row.kept_pii))
    for _, is_kept, index, group, key in sorted(items, key=lambda item: item[:3]):
        if (group, *key) not in rank_by_key:
            values_by_group[group] += 1
            rank_by_key[(group, *key)] = values_by_group[group]
        personas[is_kept][index] = rank_by_key[(group, *key)]
    ordered = replace(
        row,
        spans=tuple({**span, "persona": persona} for span, persona in zip(row.spans, personas[0])),
        kept_pii=tuple({**kept, "persona": persona} for kept, persona in zip(row.kept_pii, personas[1])),
    )
    return ordered, dict(values_by_group)
