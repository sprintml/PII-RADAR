"""Resolving which country's rules a value should be judged against.

Every region-dependent check asks here first, and when the answer is `None` it reports UNCHECKED
instead of guessing. Only a region the record states can support INVALID; a region inferred from
a sibling value caps the same failure at SUSPECT.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import phonenumbers
from stdnum import iban as stdnum_iban

from ..common.countries import (  # noqa: F401
    COUNTRY_ALIAS_BY_NAME,
    alpha2_by_country_name,
    normalize_region,
    region_from_country_name,
)

# A language pins a region only where it is effectively single-country in the corpora. `en` is
# deliberately absent: US, GB, AU, IN and CA all appear in the English pools.
DEFAULT_REGION_BY_LANGUAGE = MappingProxyType(
    {
        "fr": "FR",
        "de": "DE",
        "it": "IT",
        "es": "ES",
        "pl": "PL",
        "cs": "CZ",
        "sk": "SK",
        "lt": "LT",
        "et": "EE",
        "sv": "SE",
        "lv": "LV",
        "hu": "HU",
        "el": "GR",
        "fi": "FI",
        "ro": "RO",
        "da": "DK",
        "sl": "SI",
        "sr": "RS",
        "hr": "HR",
        "nl": "NL",
        "pt": "PT",
        "ko": "KR",
        "vi": "VN",
        "ms": "MY",
        "zh": "CN",
        "ja": "JP",
        "id": "ID",
        "tl": "PH",
        "bg": "BG",
    }
)

# Candidate regions tried when the row carries no region of its own. Ordered by corpus prevalence.
FALLBACK_REGIONS = ("US", "GB", "CA", "AU", "IN")

# How a region was arrived at. A stated region can support INVALID; an inferred one cannot.
SOURCE_REGION_COLUMN = "region"
SOURCE_LOCALE = "locale"
SOURCE_COUNTRY_SPAN = "country_span"
SOURCE_LANGUAGE = "language"
SOURCE_PHONE = "phone"
SOURCE_IBAN = "iban"
SOURCE_ZIPCODE = "zipcode"
SOURCE_NONE = "none"

INFERRED_REGION_SOURCES = frozenset({SOURCE_PHONE, SOURCE_IBAN, SOURCE_ZIPCODE})


def is_region_inferred(source: str | None) -> bool:
    """Whether the region was deduced from a sibling value rather than stated by the record."""
    return source in INFERRED_REGION_SOURCES


@dataclass(frozen=True)
class RegionResolution:
    """A region plus how confident we are allowed to be about it."""

    region: str | None
    source: str = SOURCE_NONE
    # Every signal that produced a region, keyed by source, for the record-level coherence finding.
    signals: Mapping[str, str] = MappingProxyType({})

    @property
    def is_inferred(self) -> bool:
        return is_region_inferred(self.source)


# Postcode shapes distinctive enough to name a country. `\d{5}` is deliberately absent: it is the
# US, DE, FR, ES, IT and a dozen others at once.
DISTINCTIVE_ZIP_PATTERN_BY_REGION = MappingProxyType(
    {
        "GB": re.compile(r"[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}", re.IGNORECASE),
        "CA": re.compile(r"[A-Z]\d[A-Z] ?\d[A-Z]\d", re.IGNORECASE),
        "NL": re.compile(r"\d{4} ?[A-Z]{2}", re.IGNORECASE),
        "PL": re.compile(r"\d{2}-\d{3}"),
        "PT": re.compile(r"\d{4}-\d{3}"),
        "JP": re.compile(r"\d{3}-\d{4}"),
        "BR": re.compile(r"\d{5}-\d{3}"),
        "IE": re.compile(r"[A-Z]\d[\dW] ?[A-Z\d]{4}", re.IGNORECASE),
    }
)


def region_from_phone(values: Iterable[str]) -> str | None:
    """The country a phone number names itself via its `+` prefix; parsed with no default region."""
    for value in values:
        try:
            number = phonenumbers.parse(value, None)
        except phonenumbers.NumberParseException:
            continue
        if phonenumbers.is_valid_number(number):
            code = phonenumbers.region_code_for_number(number)
            if code and code != "ZZ":
                return code
    return None


def region_from_iban(values: Iterable[str]) -> str | None:
    """The country in an IBAN's first two characters, trusted only if mod-97 passes."""
    for value in values:
        compact = re.sub(r"[^0-9A-Za-z]", "", value).upper()
        try:
            if stdnum_iban.is_valid(compact):
                return compact[:2]
        except (ValueError, KeyError, IndexError, TypeError):
            continue
    return None


def region_from_zipcode(values: Iterable[str]) -> str | None:
    """The country a postcode names, but only for shapes no other country shares."""
    for value in values:
        text = value.strip()
        matches = [
            region for region, pattern in DISTINCTIVE_ZIP_PATTERN_BY_REGION.items() if pattern.fullmatch(text)
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def infer_region(
    *,
    phone_values: Sequence[str] = (),
    iban_values: Sequence[str] = (),
    zipcode_values: Sequence[str] = (),
) -> RegionResolution:
    """Deduce a region from the record's other fields.

    Signals are ordered by how hard they are to fake (phone, IBAN, postcode). Disagreement between
    signals returns no region at all.
    """
    signals: dict[str, str] = {}
    for source, resolver, values in (
        (SOURCE_PHONE, region_from_phone, phone_values),
        (SOURCE_IBAN, region_from_iban, iban_values),
        (SOURCE_ZIPCODE, region_from_zipcode, zipcode_values),
    ):
        found = resolver(values)
        if found is not None:
            signals[source] = found
    distinct = set(signals.values())
    if len(distinct) != 1:
        return RegionResolution(None, SOURCE_NONE, MappingProxyType(dict(signals)))
    source = next(iter(signals))
    return RegionResolution(signals[source], source, MappingProxyType(dict(signals)))


def resolve_region(
    *,
    region: str | None = None,
    locale: str | None = None,
    language: str | None = None,
    country_values: Sequence[str] = (),
    phone_values: Sequence[str] = (),
    iban_values: Sequence[str] = (),
    zipcode_values: Sequence[str] = (),
) -> RegionResolution:
    """Best region for a record together with the evidence behind it.

    Priority is stated-to-deduced: `region` column, `locale`, COUNTRY span, language default, and
    only then sibling-value inference.
    """
    # Computed even for a stated region, because the signals feed the coherence check.
    inferred = infer_region(phone_values=phone_values, iban_values=iban_values, zipcode_values=zipcode_values)
    for source, candidate in (
        (SOURCE_REGION_COLUMN, normalize_region(region)),
        (SOURCE_LOCALE, normalize_region(locale)),
    ):
        if candidate is not None:
            return RegionResolution(candidate, source, inferred.signals)
    for value in country_values:
        from_country = normalize_region(value) or region_from_country_name(value)
        if from_country is not None:
            return RegionResolution(from_country, SOURCE_COUNTRY_SPAN, inferred.signals)
    if language is not None:
        from_language = DEFAULT_REGION_BY_LANGUAGE.get(language.lower())
        if from_language is not None:
            return RegionResolution(from_language, SOURCE_LANGUAGE, inferred.signals)
    return inferred


def region_for(
    *,
    region: str | None = None,
    locale: str | None = None,
    language: str | None = None,
    country_values: Sequence[str] = (),
) -> str | None:
    """Best single region for a record, or None when nothing pins it."""
    return resolve_region(
        region=region, locale=locale, language=language, country_values=country_values
    ).region


def candidate_regions(resolved: str | None, *, language: str | None = None) -> tuple[str, ...]:
    """Regions to sweep when a value fails in its own region but may be valid elsewhere."""
    ordered: list[str] = []
    for candidate in (resolved, DEFAULT_REGION_BY_LANGUAGE.get((language or "").lower()), *FALLBACK_REGIONS):
        if candidate and candidate not in ordered:
            ordered.append(candidate)
    return tuple(ordered)
