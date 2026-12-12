"""Address components, all drawn from one registry row so they agree by construction.

The postal registry check asks whether the postcode covers the city, so both come from a single
GeoNames line. Streets are composed, since no usable street registry exists.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import tables
from .constants import PROVENANCE_FORMAT_ONLY, PROVENANCE_REGISTRY

# `BUILDINGNUM_RE` accepts up to ten characters.
MAX_BUILDING_NUMBER = 240
BUILDING_SUFFIX_LETTERS = "ABC"
# Probability a country that uses suffixes gets one on any one record.
BUILDING_SUFFIX_SHARE = 0.15


def complete_postcode(region: str, registry_code: str, rng: np.random.Generator) -> str:
    """Fill in the part of a postcode the registry does not store (UK outward code, Canadian FSA).

    The completion is appended after the first token and never inside it; that token is the registry key.
    """
    completion = tables.POSTCODE_COMPLETION_BY_REGION.get(region)
    if completion is None:
        return registry_code
    separator, template = completion
    letters = tables.POSTCODE_LETTERS_BY_REGION.get(region, tables.DEFAULT_POSTCODE_LETTERS)
    alphabet = letters + "0123456789"
    filled = []
    for slot in template:
        if slot == "9":
            filled.append(str(int(rng.integers(0, 10))))
        elif slot == "A":
            filled.append(letters[int(rng.integers(0, len(letters)))])
        else:
            filled.append(alphabet[int(rng.integers(0, len(alphabet)))])
    return f"{registry_code}{separator}{''.join(filled)}"


def street_types(language: str) -> Sequence[str]:
    """The thoroughfare types this record's language is judged against; uncovered languages get English."""
    return tables.STREET_TYPE_BY_LANGUAGE.get(language, tables.DEFAULT_STREET_TYPES)


def compose_street(toponym: str, language: str, rng: np.random.Generator) -> str:
    """Type and toponym, always as two tokens: the validator matches folded tokens, so compounds score SUSPECT."""
    types = street_types(language)
    street_type = types[int(rng.integers(0, len(types)))]
    head = toponym.split(",")[0].strip()
    if language in tables.TYPE_FIRST_LANGUAGES:
        return f"{street_type} {head}"
    return f"{head} {street_type}"


def building_number(region: str, rng: np.random.Generator) -> str:
    """A house number, occasionally with the letter suffix its country actually uses."""
    number = int(rng.integers(1, MAX_BUILDING_NUMBER))
    if region in tables.BUILDING_SUFFIX_REGIONS and rng.random() < BUILDING_SUFFIX_SHARE:
        letter = BUILDING_SUFFIX_LETTERS[int(rng.integers(0, len(BUILDING_SUFFIX_LETTERS)))]
        return f"{number}{letter}"
    return str(number)


def address_order(region: str) -> tuple[str, ...]:
    return tables.ADDRESS_ORDER_BY_REGION.get(region, tables.ADDRESS_ORDER_EURO)


def compose_address(component_by_name: dict[str, str], region: str) -> str:
    """The record's components joined in its country's order, so each appears verbatim for corroboration."""
    parts = [component_by_name.get(name, "") for name in address_order(region)]
    return ", ".join(part for part in parts if part)


def provenance_for_postcode(region: str) -> str:
    """Registry-sourced, unless the country has no registry row at all."""
    if region in tables.POSTCODE_COMPLETION_BY_REGION:
        return f"{PROVENANCE_REGISTRY}:{region}+completed"
    return f"{PROVENANCE_REGISTRY}:{region}"


PROVENANCE_STREET = PROVENANCE_FORMAT_ONLY + ":composed"
