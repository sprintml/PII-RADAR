"""The postcode format of each country."""

from __future__ import annotations

import re
from types import MappingProxyType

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
