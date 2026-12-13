"""Postcode, building-number and country checks."""

import pytest

from src.detection_bench.pii_quality.registry import validate_value
from src.detection_bench.pii_quality.taxonomy import Kind
from src.detection_bench.pii_quality.verdict import Status


@pytest.mark.parametrize(
    "value, region, expected_status",
    [
        # Every one of these appears in `openpii_english`, which mixes locales in one ZIPCODE pool.
        ("80227-3909", "US", Status.VALID),
        ("EH7 4DR", "GB", Status.VALID),
        ("B0N 1X0", "CA", Status.VALID),
        ("122004", "IN", Status.VALID),
        ("00-950", "PL", Status.VALID),
        # Right postcode, wrong country for the row.
        ("EH7 4DR", "US", Status.INVALID),
        ("80227-3909", "GB", Status.INVALID),
        # Truncated Canadian postcode.
        ("V9X", "CA", Status.INVALID),
    ],
)
def test_zipcode_against_a_known_region(make_context, value, region, expected_status):
    assert validate_value(value, make_context(Kind.ZIPCODE, region=region)).status is expected_status


@pytest.mark.parametrize("value", ["EH7 4DR", "80227-3909", "122004", "B0N 1X0"])
def test_zipcode_without_a_region_is_unchecked(make_context, value):
    """The guard that keeps a locale-mixed pool from producing thousands of false failures."""
    verdict = validate_value(value, make_context(Kind.ZIPCODE))
    assert verdict.status is Status.UNCHECKED
    assert "zip_region_format" in {c.name for c in verdict.checks if c.status is Status.UNCHECKED}


def test_zipcode_that_is_not_postcode_shaped_is_invalid_regardless_of_region(make_context):
    assert validate_value("not a postcode at all!", make_context(Kind.ZIPCODE)).status is Status.INVALID


@pytest.mark.parametrize(
    "value, expected_status",
    [("42", Status.VALID), ("12B", Status.VALID), ("221/3", Status.VALID), ("", Status.INVALID)],
)
def test_building_number(make_context, value, expected_status):
    assert validate_value(value, make_context(Kind.BUILDING_NUMBER)).status is expected_status


@pytest.mark.parametrize(
    "value, expected_status",
    [
        ("Poland", Status.VALID),
        ("PL", Status.VALID),
        ("POL", Status.VALID),
        ("United States", Status.VALID),
        ("Czech Republic", Status.VALID),
        # Unknown names stay SUSPECT: local-language exonyms are legitimate, not defects.
        ("Freedonia", Status.SUSPECT),
    ],
)
def test_country(make_context, value, expected_status):
    assert validate_value(value, make_context(Kind.COUNTRY)).status is expected_status
