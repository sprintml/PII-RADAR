"""Cross-field corroboration: judging a value by the rest of the record it sits in.

Corroboration is positive-only: a check here reports VALID or nothing at all, never SUSPECT or
INVALID, because absence of corroboration is not evidence of a defect. Contradiction between
fields is reported at the record level as a `region_incoherent` finding, not as a span status.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from functools import lru_cache

from .taxonomy import Kind
from .verdict import CheckResult, Status, ValueContext

# Below this length a token (`an`, `de`, `van`) matches by accident.
MIN_TOKEN_LENGTH = 3
# `[\W_]` rather than `[^0-9a-z]`, which would fold every non-Latin value to the empty string.
NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)

# Placeholder checks that a corroboration replaces, since UNCHECKED would otherwise outrank it.
SUPERSEDED_BY_CORROBORATION = frozenset({"no_value_validator"})

IDENTITY_KINDS = (Kind.PERSON_NAME, Kind.USERNAME, Kind.EMAIL)
# Kinds that a postal address is expected to contain verbatim.
ADDRESS_COMPONENT_KINDS = (Kind.STREET, Kind.CITY, Kind.ZIPCODE, Kind.BUILDING_NUMBER, Kind.COUNTRY)


@lru_cache(maxsize=200_000)
def fold(text: str) -> str:
    """Casefolded, accent-stripped, alphanumeric-only form for substring comparison."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_marks = "".join(c for c in decomposed if not unicodedata.combining(c))
    return NON_ALNUM_RE.sub("", without_marks)


def fold_tokens(text: str) -> tuple[str, ...]:
    """The value's words, folded, keeping only those long enough to match on purpose."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_marks = "".join(c for c in decomposed if not unicodedata.combining(c))
    return tuple(t for t in NON_ALNUM_RE.split(without_marks) if len(t) >= MIN_TOKEN_LENGTH)


def _local_part(address: str) -> str:
    """The folded local part of an email address, or the whole value if there is no `@`."""
    return fold(address.rpartition("@")[0] or address)


def _identity_corroboration(value: str, context: ValueContext) -> CheckResult | None:
    """Whether another identity field on the record is built from this value, or vice versa."""
    tokens = fold_tokens(value)
    folded = fold(value)
    if not tokens:
        return None
    for kind in IDENTITY_KINDS:
        if kind is context.kind:
            continue
        for sibling in context.siblings(kind):
            haystack = _local_part(sibling) if kind is Kind.EMAIL else fold(sibling)
            if not haystack:
                continue
            # Either direction counts, since which field was generated from which is unknown.
            sibling_tokens = fold_tokens(sibling.rpartition("@")[0] or sibling)
            if any(token in haystack for token in tokens) or any(token in folded for token in sibling_tokens):
                return CheckResult(
                    "identity_corroborated",
                    Status.VALID,
                    f"reproduced in the record's {kind}",
                    {"corroborating_kind": str(kind), "corroborating_value": sibling[:80]},
                )
    return None


def _address_corroboration(value: str, context: ValueContext) -> CheckResult | None:
    """Whether the record's postal address contains this component verbatim."""
    folded = fold(value)
    if len(folded) < MIN_TOKEN_LENGTH:
        return None
    for address in context.siblings(Kind.ADDRESS):
        if folded in fold(address):
            return CheckResult(
                "component_of_address",
                Status.VALID,
                "appears inside the record's address",
                {"address": address[:120]},
            )
    return None


def _address_completeness(value: str, context: ValueContext) -> CheckResult | None:
    """Whether an ADDRESS value actually contains the components annotated beside it."""
    folded = fold(value)
    for kind in ADDRESS_COMPONENT_KINDS:
        for sibling in context.siblings(kind):
            component = fold(sibling)
            if len(component) >= MIN_TOKEN_LENGTH and component in folded:
                return CheckResult(
                    "address_components_present",
                    Status.VALID,
                    f"contains the record's {kind}",
                    {"component_kind": str(kind), "component": sibling[:80]},
                )
    return None


def corroborations(value: str, context: ValueContext) -> list[CheckResult]:
    """Every corroborating check that fires for this value. Never SUSPECT, never INVALID."""
    if not context.sibling_values:
        return []
    found: list[CheckResult] = []
    if context.kind in IDENTITY_KINDS:
        identity = _identity_corroboration(value, context)
        if identity is not None:
            found.append(identity)
    if context.kind in ADDRESS_COMPONENT_KINDS:
        component = _address_corroboration(value, context)
        if component is not None:
            found.append(component)
    if context.kind is Kind.ADDRESS:
        completeness = _address_completeness(value, context)
        if completeness is not None:
            found.append(completeness)
    return found


def region_conflict(region: str | None, signals: Mapping[str, str]) -> tuple[str, dict[str, str]] | None:
    """Whether the record's own fields name more than one country, with the full signal set."""
    named = dict(signals)
    if region is not None:
        named.setdefault("resolved", region)
    distinct = set(named.values())
    if len(distinct) < 2:
        return None
    return ("region_incoherent", named)
