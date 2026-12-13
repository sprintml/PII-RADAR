"""Postcode, building-number and country checks; a postcode is only INVALID against a stated region."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from ...common.value_patterns import BUILDINGNUM_RE, ZIPCODE_RE, normalize_text

from .. import gazetteers
from ..regions import SOURCE_ZIPCODE, alpha2_by_country_name, is_region_inferred
from ..registry import register
from ..taxonomy import Kind
from ..verdict import CheckResult, Status, ValueContext

ZIP_PATTERN_BY_REGION = MappingProxyType(
    {
        "US": re.compile(r"\d{5}(?:-\d{4})?"),
        "GB": re.compile(r"[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}", re.IGNORECASE),
        "CA": re.compile(r"[A-Z]\d[A-Z] ?\d[A-Z]\d", re.IGNORECASE),
        "DE": re.compile(r"\d{5}"),
        "FR": re.compile(r"\d{5}"),
        "ES": re.compile(r"\d{5}"),
        "IT": re.compile(r"\d{5}"),
        "FI": re.compile(r"\d{5}"),
        "TR": re.compile(r"\d{5}"),
        "MX": re.compile(r"\d{5}"),
        "MY": re.compile(r"\d{5}"),
        "TH": re.compile(r"\d{5}"),
        "ID": re.compile(r"\d{5}"),
        "IN": re.compile(r"\d{6}"),
        "CN": re.compile(r"\d{6}"),
        "RU": re.compile(r"\d{6}"),
        "SG": re.compile(r"\d{6}"),
        "VN": re.compile(r"\d{5,6}"),
        "PL": re.compile(r"\d{2}-\d{3}"),
        "CZ": re.compile(r"\d{3} ?\d{2}"),
        "SK": re.compile(r"\d{3} ?\d{2}"),
        "GR": re.compile(r"\d{3} ?\d{2}"),
        "SE": re.compile(r"\d{3} ?\d{2}"),
        "NL": re.compile(r"\d{4} ?[A-Z]{2}", re.IGNORECASE),
        "AT": re.compile(r"\d{4}"),
        "CH": re.compile(r"\d{4}"),
        "BE": re.compile(r"\d{4}"),
        "DK": re.compile(r"\d{4}"),
        "NO": re.compile(r"\d{4}"),
        "HU": re.compile(r"\d{4}"),
        "BG": re.compile(r"\d{4}"),
        "SI": re.compile(r"\d{4}"),
        "AU": re.compile(r"\d{4}"),
        "NZ": re.compile(r"\d{4}"),
        "ZA": re.compile(r"\d{4}"),
        "PH": re.compile(r"\d{4}"),
        "PT": re.compile(r"\d{4}(?:-\d{3})?"),
        "JP": re.compile(r"\d{3}-?\d{4}"),
        "KR": re.compile(r"\d{5}"),
        "BR": re.compile(r"\d{5}-?\d{3}"),
        "RO": re.compile(r"\d{6}"),
        "HR": re.compile(r"\d{5}"),
        "LT": re.compile(r"(?:LT-)?\d{5}", re.IGNORECASE),
        "LV": re.compile(r"(?:LV-)?\d{4}", re.IGNORECASE),
        "EE": re.compile(r"\d{5}"),
        "IE": re.compile(r"[A-Z]\d{2} ?[A-Z\d]{4}", re.IGNORECASE),
    }
)


@register(Kind.ZIPCODE)
def check_zipcode(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    if not ZIPCODE_RE.fullmatch(text):
        return [CheckResult("zip_charset", Status.INVALID, "not postcode-shaped")]
    checks = [CheckResult("zip_charset", Status.VALID)]
    pattern = ZIP_PATTERN_BY_REGION.get(context.region or "")
    if context.region_source == SOURCE_ZIPCODE:
        # A region deduced from this record's own postcode cannot confirm that postcode.
        checks.append(CheckResult("zip_region_format", Status.UNCHECKED, "region was inferred from a postcode"))
    elif pattern is None:
        checks.append(
            CheckResult("zip_region_format", Status.UNCHECKED, f"no postcode pattern for region {context.region!r}")
        )
    elif pattern.fullmatch(text):
        checks.append(CheckResult("zip_region_format", Status.VALID, evidence={"region": context.region or ""}))
    else:
        status = Status.SUSPECT if is_region_inferred(context.region_source) else Status.INVALID
        checks.append(
            CheckResult(
                "zip_region_format",
                status,
                f"not a {context.region} postcode",
                {"region": context.region or "", "region_source": context.region_source or ""},
            )
        )
    postal = _postal_registry_check(text, context)
    if postal is not None:
        checks.append(postal)
    return checks


def _registry_lookup(places_by_code: Mapping[str, tuple[str, ...]], text: str) -> tuple[str, ...] | None:
    """Find a postcode in a registry that may be coarser than the value.

    GeoNames stores the UK and Canada at outward-code granularity (`EH7`, `B0N`), so the first
    token is tried as a fallback.
    """
    folded = gazetteers.fold(text)
    if not folded:
        return None
    exact = places_by_code.get(folded)
    if exact is not None:
        return exact
    head = folded.split(" ", 1)[0]
    return places_by_code.get(head) if head != folded else None


def _postal_registry_check(text: str, context: ValueContext) -> CheckResult | None:
    """Look the postcode up in the country's postal registry, and against the record's city."""
    if context.region is None or context.region_source == SOURCE_ZIPCODE:
        return None
    places_by_code = gazetteers.postal_places(context.region)
    if places_by_code is None:
        return None
    places = _registry_lookup(places_by_code, text)
    if places is None:
        # GeoNames postal coverage is partial for some countries, so an absent code is only a doubt.
        return CheckResult(
            "postal_registered", Status.SUSPECT, f"not in the {context.region} postal registry",
            {"region": context.region},
        )
    cities = [folded for folded in (gazetteers.fold(city) for city in context.siblings(Kind.CITY)) if folded]
    # Matched in both directions, since either side may name a district containing the other.
    if any(city == place or city in place or place in city for city in cities for place in places):
        return CheckResult("postal_city_match", Status.VALID, evidence={"region": context.region})
    # A mismatch is only attributable when the record names exactly one city.
    if len(cities) != 1:
        return CheckResult("postal_registered", Status.VALID, evidence={"region": context.region})
    return CheckResult(
        "postal_city_match",
        Status.SUSPECT,
        f"postcode covers {places[0] if places else '?'}, record says {cities[0]}",
        {"region": context.region, "postal_places": ",".join(places[:3])},
    )


@register(Kind.BUILDING_NUMBER)
def check_building_number(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    valid = bool(BUILDINGNUM_RE.fullmatch(text))
    return [
        CheckResult(
            "building_number_format",
            Status.VALID if valid else Status.INVALID,
            "" if valid else "not a building number",
        )
    ]


@register(Kind.COUNTRY)
def check_country(value: str, context: ValueContext) -> Sequence[CheckResult]:
    """Membership in ISO-3166. Unknown names are SUSPECT: local-language exonyms are legitimate."""
    text = normalize_text(value).strip().casefold()
    known = alpha2_by_country_name()
    if not known:
        return [CheckResult("country_known", Status.UNCHECKED, "country table not available")]
    if text in known:
        return [CheckResult("country_known", Status.VALID)]
    return [CheckResult("country_known", Status.SUSPECT, "not an ISO-3166 English name or code")]
