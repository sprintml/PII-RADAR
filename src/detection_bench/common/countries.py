"""ISO-3166 country names and codes, from the bundled `resources/countries.json`."""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

# ISO-3166 alpha-2 codes are exactly two ASCII letters; anything else is a parsing accident.
ALPHA2_LENGTH = 2

COUNTRIES_PATH = Path(__file__).resolve().parents[1] / "resources" / "countries.json"

# Common English names (Mockaroo's, among others) that are not the ISO-3166 short name.
COUNTRY_ALIAS_BY_NAME = MappingProxyType(
    {
        "palestinian territory": "PS",
        "macedonia": "MK",
        "kosovo": "XK",
        "micronesia": "FM",
        "reunion": "RE",
        "aland islands": "AX",
        "bonaire, saint eustatius and saba": "BQ",
        "curacao": "CW",
        "u.s. virgin islands": "VI",
        "sint maarten": "SX",
        "cocos islands": "CC",
        "falkland islands": "FK",
        "saint martin": "MF",
        "saint helena": "SH",
        "british virgin islands": "VG",
        "saint barthelemy": "BL",
    }
)


@lru_cache(maxsize=1)
def alpha2_by_country_name() -> Mapping[str, str]:
    """Casefolded ISO-3166 name, alpha-2 and alpha-3 to alpha-2."""
    if not COUNTRIES_PATH.exists():
        return {}
    index: dict[str, str] = dict(COUNTRY_ALIAS_BY_NAME)
    for record in json.loads(COUNTRIES_PATH.read_text(encoding="utf-8")):
        alpha2 = str(record["alpha2"])
        for key in ("name", "alpha2", "alpha3"):
            value = record.get(key)
            if value:
                index.setdefault(str(value).casefold(), alpha2)
    return index


def region_from_country_name(value: str | None) -> str | None:
    """Resolve a country name (or code) to an alpha-2 region."""
    if not value:
        return None
    return alpha2_by_country_name().get(value.strip().casefold())


def normalize_region(value: str | None) -> str | None:
    """Coerce a region-ish string (bare code or `en_US`-style locale) to an alpha-2 code, or None."""
    if not value:
        return None
    text = value.strip().replace("-", "_")
    candidate = text.rsplit("_", 1)[-1] if "_" in text else text
    if len(candidate) != ALPHA2_LENGTH or not candidate.isalpha():
        return None
    return candidate.upper()


@lru_cache(maxsize=1)
def name_by_alpha2() -> dict[str, str]:
    """ISO-3166 English names keyed by code, taking the longest non-code name per country."""
    best: dict[str, str] = {}
    for name, alpha2 in alpha2_by_country_name().items():
        if len(name) <= 3:
            continue
        if alpha2 not in best or len(name) > len(best[alpha2]):
            best[alpha2] = name
    return {alpha2: name.title() for alpha2, name in best.items()}
