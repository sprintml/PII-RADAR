"""Which country's rules a value is judged against: the language defaults and the fallbacks."""

from __future__ import annotations

from types import MappingProxyType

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
