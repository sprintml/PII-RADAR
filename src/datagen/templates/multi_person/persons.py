"""Who is who in one `<TYPE>` template: the persons it names and which spans and kept values belong to each.

Persons are counted the way the benchmark gold is (`benchmarks.persons`): name mentions grouped by containment. The
two sources say different things about who owns a value:

- OpenPII's span `persona` is the upstream `label_index`, a per-label counter of distinct values, not a person id
  (4,087 whitespace-adjacent given-name/surname pairs carry different indices in 82k rows). An OpenPII template is
  therefore attributed only when it names one person, and then every value in it is that person's.
- Privasis marks the record's subject (persona 1) and everyone else (0). Another person is a role prefix of the
  attribute key (`reference_1_phone` -> `reference_1`) whose name keys name exactly one person.

A person's core groups are the profile fields it holds a valid value of: e-mail, phone, address, birth, ID.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

from ...benchmarks.persons import (
    ADDRESS_KIND,
    AGE_KIND,
    CITY_KIND,
    COUNTRY_KIND,
    IDENTITY_KIND_BY_LABEL,
    IDENTITY_KINDS,
    NAME_LABEL,
    POSTCODE_KIND,
    SEX_KIND,
    NameMention,
    count_persons,
    distinct_values,
    identity_key,
    is_name_span,
    name_mentions,
    other_field_key,
)
from ..openpii import SOURCE_OPENPII
from ..privasis import SOURCE_PRIVASIS
from ..privasis_candidates import SUBJECT_PERSONA
from ..types import (
    ADDRESS,
    ADDRESS_CITY,
    ADDRESS_COUNTRY,
    ADDRESS_STREET,
    ADDRESS_TYPES,
    ADDRESS_ZIPCODE,
    CREDIT_CARD,
    DOB,
    DRIVER_LICENSE,
    EMAIL,
    FULL_NAME,
    GIVEN_NAME,
    NAME_TYPE_SET,
    NATIONAL_ID,
    PASSPORT,
    PHONE,
    SURNAME,
    TAX_ID,
)

EMAIL_GROUP: Final = "email"
PHONE_GROUP: Final = "phone"
ADDRESS_GROUP: Final = "address"
BIRTH_GROUP: Final = "birth"
ID_GROUP: Final = "id"
CORE_GROUPS: Final = (EMAIL_GROUP, PHONE_GROUP, ADDRESS_GROUP, BIRTH_GROUP, ID_GROUP)
GROUP_BIT: Final = MappingProxyType({group: 1 << index for index, group in enumerate(CORE_GROUPS)})
# The core group of every `benchmarks.persons` kind a person can hold. A country alone is no address, and an IP
# address belongs to no group.
GROUP_BY_KIND: Final = MappingProxyType(
    {
        "EMAIL": EMAIL_GROUP,
        "USERNAME": EMAIL_GROUP,
        "PHONE": PHONE_GROUP,
        ADDRESS_KIND: ADDRESS_GROUP,
        CITY_KIND: ADDRESS_GROUP,
        POSTCODE_KIND: ADDRESS_GROUP,
        "DOB": BIRTH_GROUP,
        AGE_KIND: BIRTH_GROUP,
        "NATIONAL_ID": ID_GROUP,
        "TAX_ID": ID_GROUP,
        "PASSPORT": ID_GROUP,
        "DRIVER_LICENSE": ID_GROUP,
        "CREDIT_CARD": ID_GROUP,
    }
)
# The kinds a profile holds exactly one value of: a person with two of one cannot be one profile.
ONE_VALUE_KINDS: Final = (*IDENTITY_KINDS, AGE_KIND, SEX_KIND)

# The `benchmarks.persons` identity label of a template type or kept label, and the other profile field.
IDENTITY_LABEL_BY_TYPE: Final = MappingProxyType(
    {kind: kind for kind in (EMAIL, PHONE, DOB, CREDIT_CARD, NATIONAL_ID, TAX_ID, PASSPORT, DRIVER_LICENSE)}
)
IDENTITY_LABEL_BY_KEPT: Final = MappingProxyType(
    {"USERNAME": "USERNAME", "IPV4": "IPV4", "IPV6": "IPV6", "IP_ADDRESS": "IPV4", "IP": "IPV4"}
)
FIELD_BY_TYPE: Final = MappingProxyType(
    {
        ADDRESS: ADDRESS_KIND,
        ADDRESS_STREET: ADDRESS_KIND,
        ADDRESS_CITY: CITY_KIND,
        ADDRESS_ZIPCODE: POSTCODE_KIND,
        ADDRESS_COUNTRY: COUNTRY_KIND,
    }
)
FIELD_BY_KEPT: Final = MappingProxyType({"AGE": AGE_KIND, "SEX": SEX_KIND, "GENDER": SEX_KIND})
# Template types regen_train fills from a profile other than names: a value of one of these needs an owner.
OWNED_TYPES: Final = frozenset(
    {EMAIL, PHONE, DOB, CREDIT_CARD, NATIONAL_ID, TAX_ID, PASSPORT, DRIVER_LICENSE, *ADDRESS_TYPES}
)
# Kept labels regen_train fills from a profile (`planning.KEPT_FIELDS`); every other kept label stays verbatim.
PROFILE_KEPT_LABELS: Final = frozenset({"AGE", "SEX", "GENDER", "IP_ADDRESS", "IPV4", "IP"})

# OpenPII name types in the slots `benchmarks.persons.part_slot` reads; Privasis keeps its attribute key.
OPENPII_NAME_LABEL_BY_TYPE: Final = MappingProxyType(
    {GIVEN_NAME: "first_name", SURNAME: "last_name", FULL_NAME: "full_name"}
)
OPENPII_MIDDLE_LABEL: Final = "MIDDLENAME"
OPENPII_MIDDLE_NAME: Final = "middle_name"

# Trailing key words that name the field rather than the person (`witness_1_phone_number` -> `witness_1`).
FIELD_WORDS: Final = frozenset(
    {
        "addr",
        "address",
        "age",
        "birth",
        "birthday",
        "card",
        "cell",
        "city",
        "code",
        "contact",
        "country",
        "credit",
        "date",
        "details",
        "dob",
        "driver",
        "drivers",
        "driving",
        "e",
        "email",
        "first",
        "full",
        "gender",
        "given",
        "handle",
        "home",
        "id",
        "identification",
        "info",
        "ip",
        "last",
        "licence",
        "license",
        "mail",
        "maiden",
        "middle",
        "mobile",
        "name",
        "national",
        "no",
        "num",
        "number",
        "of",
        "passport",
        "personal",
        "phone",
        "post",
        "postal",
        "postcode",
        "residence",
        "residential",
        "security",
        "sex",
        "social",
        "ssn",
        "street",
        "surname",
        "tax",
        "tel",
        "telephone",
        "town",
        "username",
        "work",
        "zip",
        "zipcode",
    }
)
KEY_SPLIT_RE: Final = re.compile(r"[^0-9a-z]+")
# One template row as read from the parquet shards.
TemplateRecord = Mapping[str, Any]

# Why a template cannot be attributed.
NO_PERSON: Final = "no_person"
SEVERAL_PERSONS: Final = "several_persons"
NAME_OFF_SUBJECT: Final = "name_off_subject"
FOREIGN_VALUE: Final = "foreign_value"
OTHER_PROFILE_KEPT: Final = "other_profile_kept"
UNNAMED_SUBJECT: Final = "unnamed_subject"
UNATTRIBUTED_NAME: Final = "unattributed_name"
SHARED_ROLE: Final = "shared_role"
COUNT_MISMATCH: Final = "count_mismatch"
ORPHAN_VALUE: Final = "orphan_value"


@dataclass(frozen=True)
class Person:
    """One person of a template.

    `spans` and `kept` index the row's `spans` and `kept_pii` this person owns (the values regen_train fills from
    its profile). `groups` are the core groups it holds a valid value of. `max_values` is the most distinct values
    it owns of one `ONE_VALUE_KINDS` kind (1 when one profile describes it). `keys` are its identity values as
    `<kind>:<key>`, and `names` its name mentions, longest first.
    """

    spans: tuple[int, ...]
    kept: tuple[int, ...]
    groups: frozenset[str]
    max_values: int
    first_name_start: int
    names: tuple[str, ...]
    mentions: tuple[NameMention, ...]
    keys: frozenset[str]

    @property
    def groups_mask(self) -> int:
        """The person's core groups as bits of `GROUP_BIT`."""
        return sum(GROUP_BIT[group] for group in self.groups)


@dataclass(frozen=True)
class Attribution:
    """A template's persons in order of their first name mention, or the reason it cannot be attributed."""

    persons: tuple[Person, ...] = ()
    reason: str = ""

    @property
    def ok(self) -> bool:
        """Whether every value that needs an owner has one."""
        return not self.reason


def role_of(key: object) -> str:
    """The person a Privasis attribute key names: the key without its trailing field words."""
    tokens = [token for token in KEY_SPLIT_RE.split(str(key or "").casefold()) if token]
    while tokens and tokens[-1] in FIELD_WORDS:
        tokens.pop()
    return "_".join(tokens)


def name_gold(span: TemplateRecord, source: str) -> dict[str, object]:
    """A name span in the benchmark gold shape `benchmarks.persons` reads: the label, and a source label whose
    suffix gives the name part's slot."""
    if source == SOURCE_OPENPII:
        is_middle = span["source_label"] == OPENPII_MIDDLE_LABEL
        label = OPENPII_MIDDLE_NAME if is_middle else OPENPII_NAME_LABEL_BY_TYPE[str(span["type"])]
    else:
        label = str(span["source_label"])
    return {
        "start": span["start"],
        "end": span["end"],
        "label": NAME_LABEL,
        "value": str(span["value"] or ""),
        "source_label": label,
    }


def value_key(item: TemplateRecord, language: str | None, *, kept: bool) -> tuple[str, str] | None:
    """The `benchmarks.persons` kind of a non-name span or kept value and its distinct-count key; None when the value
    is not a valid value of a profile field (a role e-mail, an age of 400, a placeholder country)."""
    label = str(item["label"] if kept else item["type"])
    value = str(item["value"] or "")
    identity = (IDENTITY_LABEL_BY_KEPT if kept else IDENTITY_LABEL_BY_TYPE).get(label)
    if identity is not None and (key := identity_key(identity, value, language)):
        return IDENTITY_KIND_BY_LABEL[identity], key
    field = (FIELD_BY_KEPT if kept else FIELD_BY_TYPE).get(label)
    source_label = label if kept else item.get("source_label")
    if field is not None and (key := other_field_key(field, value, source_label)):
        return field, key
    return None


def _value_keys(row: TemplateRecord, spans: Iterable[int], kept: Iterable[int]) -> dict[str, set[str]]:
    language = row.get("language")
    keys: dict[str, set[str]] = defaultdict(set)
    for index in spans:
        span = row["spans"][index]
        if span["type"] not in NAME_TYPE_SET and (found := value_key(span, language, kept=False)):
            keys[found[0]].add(found[1])
    for index in kept:
        if found := value_key(row["kept_pii"][index], language, kept=True):
            keys[found[0]].add(found[1])
    return keys


def _person(
    row: TemplateRecord,
    *,
    owned: tuple[Sequence[int], Sequence[int]],
    held: tuple[Sequence[int], Sequence[int]],
    name_spans: Sequence[int],
    mentions: Sequence[NameMention],
) -> Person:
    """A person owning the `owned` (spans, kept) indices and holding the core groups of the `held` ones."""
    owned_keys = _value_keys(row, *owned)
    held_keys = owned_keys if held == owned else _value_keys(row, *held)
    return Person(
        spans=tuple(owned[0]),
        kept=tuple(owned[1]),
        groups=frozenset(GROUP_BY_KIND[kind] for kind in held_keys if kind in GROUP_BY_KIND),
        max_values=max(
            (distinct_values(kind, owned_keys[kind]) for kind in ONE_VALUE_KINDS if owned_keys.get(kind)), default=0
        ),
        first_name_start=min(int(row["spans"][index]["start"]) for index in name_spans),
        names=tuple(sorted({mention.value for mention in mentions}, key=lambda value: (-len(value), value))),
        mentions=tuple(mentions),
        keys=frozenset(f"{kind}:{key}" for kind in IDENTITY_KINDS for key in sorted(owned_keys.get(kind, ()))),
    )


def _named_spans(row: TemplateRecord, source: str) -> dict[int, dict[str, object]]:
    """The name spans that hold a name, as gold-shaped spans by span index."""
    golds = {
        index: name_gold(span, source) for index, span in enumerate(row["spans"]) if span["type"] in NAME_TYPE_SET
    }
    return {index: gold for index, gold in golds.items() if is_name_span(gold)}


def single_attribution(row: TemplateRecord, source: str) -> Attribution:
    """The template's one person, when it names exactly one and owns every value; else the reason it does not.

    OpenPII's index says nothing about the owner, so name grouping alone decides there. In Privasis the one person
    must be the subject (persona 1), and a value marked as someone else's (persona 0, e.g. a clinic's phone) or
    another person's age, sex or IP makes the template ineligible, so that every value a merged block hands its
    person is that person's own; the core groups count the subject's values only.
    """
    spans, kept_items = row["spans"], row["kept_pii"]
    named = _named_spans(row, source)
    if not named:
        return Attribution(reason=NO_PERSON)
    mentions = name_mentions(list(named.values()), str(row["template"]))
    if count_persons(mentions) != 1:
        return Attribution(reason=SEVERAL_PERSONS)
    owned = (range(len(spans)), range(len(kept_items)))
    held = owned
    if source == SOURCE_PRIVASIS:
        if any(spans[index]["persona"] != SUBJECT_PERSONA for index in named):
            return Attribution(reason=NAME_OFF_SUBJECT)
        if any(span["persona"] != SUBJECT_PERSONA and span["type"] in OWNED_TYPES for span in spans):
            return Attribution(reason=FOREIGN_VALUE)
        if any(item["persona"] != SUBJECT_PERSONA and item["label"] in PROFILE_KEPT_LABELS for item in kept_items):
            return Attribution(reason=OTHER_PROFILE_KEPT)
        held = (
            [index for index, span in enumerate(spans) if span["persona"] == SUBJECT_PERSONA],
            [index for index, item in enumerate(kept_items) if item["persona"] == SUBJECT_PERSONA],
        )
    person = _person(row, owned=owned, held=held, name_spans=sorted(named), mentions=mentions)
    return Attribution(persons=(person,))


def privasis_attribution(row: TemplateRecord) -> Attribution:
    """A Privasis record's persons: the named subject and one person per role whose name keys name one person.

    Every value regen_train fills from a profile must have an owner: a persona-0 value of an `OWNED_TYPES` type
    whose key names no person, or another person's age, sex or IP, makes the record ineligible. Values that only
    sometimes become slots (a DATE with a birth cue) and verbatim kept values fold onto the subject, as in the
    one-profile build.
    """
    spans, kept_items = row["spans"], row["kept_pii"]
    text = str(row["template"])
    named = _named_spans(row, SOURCE_PRIVASIS)
    subject_names = [index for index in named if spans[index]["persona"] == SUBJECT_PERSONA]
    if not subject_names:
        return Attribution(reason=UNNAMED_SUBJECT)
    names_by_role: dict[str, list[int]] = defaultdict(list)
    for index in named:
        if spans[index]["persona"] == SUBJECT_PERSONA:
            continue
        role = role_of(spans[index]["source_label"])
        if not role:
            return Attribution(reason=UNATTRIBUTED_NAME)
        names_by_role[role].append(index)
    roles = sorted(names_by_role)
    name_groups = [subject_names, *(names_by_role[role] for role in roles)]
    mentions = [name_mentions([named[index] for index in group], text) for group in name_groups]
    if any(count_persons(found) != 1 for found in mentions):
        return Attribution(reason=SHARED_ROLE)
    if count_persons(name_mentions(list(named.values()), text)) != len(name_groups):
        return Attribution(reason=COUNT_MISMATCH)
    owner_by_role = {role: number for number, role in enumerate(roles, start=1)}
    owned_spans: dict[int, list[int]] = defaultdict(list)
    for index, span in enumerate(spans):
        owner = 0 if span["persona"] == SUBJECT_PERSONA else owner_by_role.get(role_of(span["source_label"]))
        if owner is None:
            if span["type"] in OWNED_TYPES:
                return Attribution(reason=ORPHAN_VALUE)
            owner = 0
        owned_spans[owner].append(index)
    if any(item["persona"] != SUBJECT_PERSONA and item["label"] in PROFILE_KEPT_LABELS for item in kept_items):
        return Attribution(reason=OTHER_PROFILE_KEPT)
    owned_kept = {0: list(range(len(kept_items)))}
    persons = [
        _person(
            row,
            owned=(owned_spans[owner], owned_kept.get(owner, [])),
            held=(owned_spans[owner], owned_kept.get(owner, [])),
            name_spans=group,
            mentions=found,
        )
        for owner, (group, found) in enumerate(zip(name_groups, mentions))
    ]
    return Attribution(persons=tuple(sorted(persons, key=lambda person: person.first_name_start)))
