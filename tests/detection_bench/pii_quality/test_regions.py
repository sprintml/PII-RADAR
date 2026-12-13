"""Region resolution from country names, including the non-ISO aliases."""

from __future__ import annotations

import pytest

from src.detection_bench.pii_quality.regions import COUNTRY_ALIAS_BY_NAME, region_from_country_name


@pytest.mark.parametrize(
    ("name", "expected"),
    [("Poland", "PL"), ("poland", "PL"), ("PL", "PL"), ("Macedonia", "MK"), (" Kosovo ", "XK"), ("Atlantis", None)],
)
def test_region_from_country_name(name: str, expected: str | None) -> None:
    assert region_from_country_name(name) == expected


def test_aliases_are_casefolded_and_two_letter() -> None:
    assert all(key == key.casefold() for key in COUNTRY_ALIAS_BY_NAME)
    assert all(len(code) == 2 and code.isupper() for code in COUNTRY_ALIAS_BY_NAME.values())
