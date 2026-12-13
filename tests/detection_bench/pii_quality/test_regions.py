"""The country a phone number names through its `+` prefix."""

from src.detection_bench.pii_quality.regions import region_from_phone


def test_phone_country_code_names_the_region():
    assert region_from_phone(["+48 512 345 678"]) == "PL"


def test_a_national_number_names_nothing():
    """Without a `+` prefix the number could be from anywhere, so it must not pin a region."""
    assert region_from_phone(["512 345 678"]) is None


def test_the_first_valid_number_decides():
    assert region_from_phone(["not a number", "+44 20 7946 0958", "+48 512 345 678"]) == "GB"
