"""Value ids: which spans and kept values of one template hold the same underlying value.

Training must rewrite a value the same way wherever it stands, and two different values differently: phone a -> a'
and phone b -> b', never a -> b'. From v3 on every span and kept value carries a `value_id`. Equal ids hold one
value whatever its spelling (`+1-415-742-9385` and `415-742-9385`, `Anna Nowak` and `Anna`); different ids hold
different values. Ids count from 1 by first appearance in the template and are unique across kinds within one
document. Who owns a value is not modelled (decision of 2026-10-07).
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import phonenumbers

from ..benchmarks.persons import _contained, fold_value, name_tokens
from .privasis import _parse_date
from .render import TemplateRow
from .types import (
    ACCOUNT_NUMBER,
    CREDIT_CARD,
    DATE,
    DOB,
    DRIVER_LICENSE,
    EMAIL,
    EMPLOYER,
    GENERIC_ID,
    IBAN,
    KEPT_ACCOUNT_NUMBER,
    KEPT_AGE,
    KEPT_GENERIC_ID,
    KEPT_IBAN,
    KEPT_IP_ADDRESS,
    KEPT_LICENSE_NUMBER,
    KEPT_SEX,
    KEPT_URL,
    KEPT_USERNAME,
    NAME_TYPE_SET,
    NATIONAL_ID,
    ORGANIZATION,
    PASSPORT,
    PHONE,
    TAX_ID,
    URL,
    USERNAME,
)

VALUE_ID_FIELD = "value_id"
PHONE_FAMILY = "phone"
IDENTIFIER_FAMILY = "identifier"
DATE_FAMILY = "date"
NAME_FAMILY = "name"
EMAIL_FAMILY = "email"
USERNAME_FAMILY = "username"
URL_FAMILY = "url"
ORGANIZATION_FAMILY = "organization"
AGE_FAMILY = "age"
SEX_FAMILY = "sex"
IP_FAMILY = "ip"
# One identifier under two id types (a number filed as both national id and tax id) is one value.
IDENTIFIER_TYPES = (CREDIT_CARD, NATIONAL_ID, TAX_ID, PASSPORT, DRIVER_LICENSE, GENERIC_ID, ACCOUNT_NUMBER, IBAN)
FAMILY_BY_TYPE = MappingProxyType(
    {
        PHONE: PHONE_FAMILY,
        EMAIL: EMAIL_FAMILY,
        USERNAME: USERNAME_FAMILY,
        URL: URL_FAMILY,
        DOB: DATE_FAMILY,
        DATE: DATE_FAMILY,
        EMPLOYER: ORGANIZATION_FAMILY,
        ORGANIZATION: ORGANIZATION_FAMILY,
        **{type_name: IDENTIFIER_FAMILY for type_name in IDENTIFIER_TYPES},
        **{type_name: NAME_FAMILY for type_name in NAME_TYPE_SET},
    }
)
# Kept labels of both sources; any other label is its own family.
FAMILY_BY_KEPT_LABEL = MappingProxyType(
    {
        KEPT_AGE: AGE_FAMILY,
        KEPT_SEX: SEX_FAMILY,
        "GENDER": SEX_FAMILY,
        KEPT_IP_ADDRESS: IP_FAMILY,
        "IPV4": IP_FAMILY,
        "IPV6": IP_FAMILY,
        "IP": IP_FAMILY,
        KEPT_USERNAME: USERNAME_FAMILY,
        KEPT_URL: URL_FAMILY,
        KEPT_GENERIC_ID: IDENTIFIER_FAMILY,
        KEPT_LICENSE_NUMBER: IDENTIFIER_FAMILY,
        KEPT_ACCOUNT_NUMBER: IDENTIFIER_FAMILY,
        KEPT_IBAN: IDENTIFIER_FAMILY,
    }
)
EXIT_PREFIX = "00"
INTERNATIONAL_PREFIXES = ("+", EXIT_PREFIX)
NATIONAL_TRUNK_PREFIX = "0"
# Name spans this close (inline spaces only) are one mention: `<GIVEN_NAME> <SURNAME>`, or `<SURNAME><GIVEN_NAME>`.
MAX_NAME_GAP = 3
_NON_DIGIT_RE = re.compile(r"\D")
_WHITESPACE_RE = re.compile(r"\s+")
_URL_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://")
_URL_WWW = "www."
_ORDINAL_RE = re.compile(r"(\d)(?:st|nd|rd|th)\b", re.IGNORECASE)
_OF_RE = re.compile(r"\bof\s+", re.IGNORECASE)

Key = tuple[object, ...]


def phone_parts(value: str) -> tuple[str, str]:
    """(calling code, national number) of a phone; the code is '' for a national spelling, whose trunk 0 is dropped."""
    stripped = value.strip()
    digits = _NON_DIGIT_RE.sub("", stripped)
    if not stripped.startswith(INTERNATIONAL_PREFIXES):
        return "", digits.lstrip(NATIONAL_TRUNK_PREFIX)
    if stripped.startswith(EXIT_PREFIX):
        digits = digits[len(EXIT_PREFIX):]
    try:
        number = phonenumbers.parse(f"+{digits}", None)
    except phonenumbers.NumberParseException:
        return "", digits
    return str(number.country_code), str(number.national_number)


def identifier_key(value: str) -> str:
    """Letters and digits, upper-cased: `EJ 839 2745` and `ej-8392745` are one identifier."""
    return "".join(char for char in value if char.isalnum()).upper()


def email_key(value: str) -> str:
    return _WHITESPACE_RE.sub("", value).casefold()


def username_key(value: str) -> str:
    return value.strip().lstrip("@").casefold()


def url_key(value: str) -> str:
    """Scheme, `www.` and a trailing slash dropped, casefolded."""
    folded = _URL_SCHEME_RE.sub("", value.strip().casefold())
    return folded.removeprefix(_URL_WWW).rstrip("/")


def date_key(value: str) -> str:
    """The calendar day in ISO form when the value parses (ordinals and `of` dropped first), else its folded text."""
    stripped = value.strip()
    for spelling in (stripped, _OF_RE.sub("", _ORDINAL_RE.sub(r"\1", stripped))):
        day = _parse_date(spelling)
        if day is not None:
            return day.isoformat()
    return fold_value(stripped)


def age_key(value: str) -> str:
    return _NON_DIGIT_RE.sub("", value) or fold_value(value)


KEY_BY_FAMILY: Mapping[str, Callable[[str], str]] = MappingProxyType(
    {
        IDENTIFIER_FAMILY: identifier_key,
        EMAIL_FAMILY: email_key,
        USERNAME_FAMILY: username_key,
        URL_FAMILY: url_key,
        DATE_FAMILY: date_key,
        AGE_FAMILY: age_key,
    }
)


def _inline_gap(template: str, end: int, start: int) -> bool:
    gap = template[end:start]
    return len(gap) <= MAX_NAME_GAP and gap.strip(" \t") == ""


@dataclass(frozen=True)
class NameClusters:
    """The name spans of one template grouped into persons.

    `containers_by_cluster` maps each ambiguous cluster (a mention contained in two persons) to the clusters that
    contain it.
    """

    cluster_by_span: Mapping[int, int]
    containers_by_cluster: Mapping[int, frozenset[int]]

    @property
    def ambiguous(self) -> int:
        return len(self.containers_by_cluster)


def name_clusters(template: str, spans: Sequence[Mapping[str, Any]]) -> tuple[dict[int, int], int]:
    """Span index -> cluster number for the name spans of one template, and how many mentions were ambiguous."""
    clusters = cluster_names(template, spans)
    return dict(clusters.cluster_by_span), clusters.ambiguous


def cluster_names(template: str, spans: Sequence[Mapping[str, Any]]) -> NameClusters:
    """The person clusters of the name spans of one template.

    Adjacent name spans (`<GIVEN_NAME> <SURNAME>`) form one mention. Mentions group the way
    `benchmarks.persons.group_names` groups them, largest first: a mention whose name tokens all occur in exactly one
    larger person is that person. A mention contained in two persons (`Smith` beside `John Smith` and `Jane Smith`)
    stays a person of its own and counts as ambiguous; a span with no name token is always its own.
    """
    order = sorted((index for index, span in enumerate(spans) if span["type"] in NAME_TYPE_SET),
                   key=lambda index: int(spans[index]["start"]))
    mentions: list[list[int]] = []
    for index in order:
        if mentions and _inline_gap(template, int(spans[mentions[-1][-1]]["end"]), int(spans[index]["start"])):
            mentions[-1].append(index)
        else:
            mentions.append([index])
    tokens_by_mention = [frozenset().union(*(name_tokens(str(spans[index]["value"])) for index in mention))
                         for mention in mentions]
    distinct = sorted({tokens for tokens in tokens_by_mention if tokens},
                      key=lambda tokens: (-sum(map(len, tokens)), -len(tokens), sorted(tokens)))
    persons: list[frozenset[str]] = []
    cluster_by_tokens: dict[frozenset[str], int] = {}
    containers_by_cluster: dict[int, frozenset[int]] = {}
    for tokens in distinct:
        containers = {cluster_by_tokens[person] for person in persons if _contained(tokens, person)}
        if len(containers) == 1:
            cluster_by_tokens[tokens] = containers.pop()
            continue
        if containers:
            containers_by_cluster[len(persons)] = frozenset(containers)
        cluster_by_tokens[tokens] = len(persons)
        persons.append(tokens)
    cluster_by_span: dict[int, int] = {}
    next_cluster = len(persons)
    for mention, tokens in zip(mentions, tokens_by_mention):
        if tokens:
            cluster = cluster_by_tokens[tokens]
        else:
            cluster, next_cluster = next_cluster, next_cluster + 1
        cluster_by_span.update({index: cluster for index in mention})
    return NameClusters(cluster_by_span=cluster_by_span, containers_by_cluster=containers_by_cluster)


def _value_key(family: str, value: str) -> str:
    key_of = KEY_BY_FAMILY.get(family)
    return key_of(value) if key_of is not None else fold_value(value) or value.strip().casefold()


def value_keys(row: TemplateRow) -> tuple[list[Key], list[Key]]:
    """The comparable key of every span and kept value; two items hold one value exactly when their keys are equal.

    A national phone spelling takes the calling code of the one international number of the document with the same
    national number; with none or several it stays national.
    """
    clusters, _ = name_clusters(row.template, row.spans)
    span_keys: list[Key] = []
    for index, span in enumerate(row.spans):
        type_name, value = str(span["type"]), str(span["value"])
        family = FAMILY_BY_TYPE.get(type_name, type_name)
        if family == NAME_FAMILY:
            span_keys.append((NAME_FAMILY, clusters[index]))
        elif family == PHONE_FAMILY:
            span_keys.append((PHONE_FAMILY, *phone_parts(value)))
        else:
            span_keys.append((family, _value_key(family, value)))
    codes_by_national: dict[str, set[str]] = defaultdict(set)
    for key in span_keys:
        if key[0] == PHONE_FAMILY and key[1]:
            codes_by_national[str(key[2])].add(str(key[1]))
    for index, key in enumerate(span_keys):
        if key[0] == PHONE_FAMILY and not key[1] and len(codes := codes_by_national.get(str(key[2]), set())) == 1:
            span_keys[index] = (PHONE_FAMILY, next(iter(codes)), key[2])
    kept_keys: list[Key] = []
    for kept in row.kept_pii:
        label = str(kept["label"])
        family = FAMILY_BY_KEPT_LABEL.get(label, label)
        kept_keys.append((family, _value_key(family, str(kept["value"]))))
    # A value with nothing comparable left (no letter or digit) only ever matches itself.
    span_keys = [key if key[-1] != "" else ("span", index) for index, key in enumerate(span_keys)]
    kept_keys = [key if key[-1] != "" else ("kept", index) for index, key in enumerate(kept_keys)]
    return span_keys, kept_keys


def assign_value_ids(row: TemplateRow) -> TemplateRow:
    """The row with `value_id` on every span and kept value: 1.. by first appearance, equal for one value."""
    span_keys, kept_keys = value_keys(row)
    items = sorted(
        [(int(span["start"]), 0, index) for index, span in enumerate(row.spans)]
        + [(int(kept["start"]), 1, index) for index, kept in enumerate(row.kept_pii)]
    )
    id_by_key: dict[Key, int] = {}
    span_ids = [0] * len(row.spans)
    kept_ids = [0] * len(row.kept_pii)
    for _, is_kept, index in items:
        key = kept_keys[index] if is_kept else span_keys[index]
        value_id = id_by_key.setdefault(key, len(id_by_key) + 1)
        if is_kept:
            kept_ids[index] = value_id
        else:
            span_ids[index] = value_id
    return replace(
        row,
        spans=tuple({**span, VALUE_ID_FIELD: value_id} for span, value_id in zip(row.spans, span_ids)),
        kept_pii=tuple({**kept, VALUE_ID_FIELD: value_id} for kept, value_id in zip(row.kept_pii, kept_ids)),
    )
