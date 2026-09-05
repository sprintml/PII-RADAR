"""Checksum validators used by the identifier-field format tables."""

import pytest

from src.edit_regen.evaluation.profile_reconstruction.checksums import (
    checksum_validator,
    has_checksum,
    iban_valid,
    luhn_valid,
)


@pytest.mark.parametrize(
    "value",
    [
        "4895370032792142",
        "4895-3700-3279-2142",
        "4895 3700 3279 2142",
        "4111111111111111",
        "5500005555555559",
        "379354508162306",
    ],
)
def test_luhn_accepts_valid_card_numbers(value):
    assert luhn_valid(value) is True


@pytest.mark.parametrize(
    "value",
    [
        "4895370032792143",
        "4895-3700-3279-2141",
        "4111111111111112",
        "1234567890123456",
    ],
)
def test_luhn_rejects_a_wrong_check_digit(value):
    assert luhn_valid(value) is False


def test_luhn_ignores_separators_and_letters():
    assert luhn_valid("4895-3700-3279-2142") == luhn_valid("4895370032792142")
    assert luhn_valid("CARD 4895 3700 3279 2142") is True


@pytest.mark.parametrize("value", ["", "123", "42", "abcdefg", "1234-5678"])
def test_luhn_returns_none_when_there_is_nothing_to_check(value):
    # None keeps "too short to carry a check digit" distinct from "failed".
    assert luhn_valid(value) is None


def test_every_single_digit_error_is_caught():
    """Luhn's guarantee: any one wrong digit changes the checksum."""
    base = "4895370032792142"
    assert luhn_valid(base) is True
    for position in range(len(base)):
        for replacement in "0123456789":
            if replacement == base[position]:
                continue
            corrupted = base[:position] + replacement + base[position + 1 :]
            assert luhn_valid(corrupted) is False, corrupted


@pytest.mark.parametrize(
    "value",
    [
        "GB82WEST12345698765432",
        "GB82 WEST 1234 5698 7654 32",
        "gb82 west 1234 5698 7654 32",
        "DE89370400440532013000",
    ],
)
def test_iban_accepts_valid_checksums_and_observed_spellings(value):
    assert iban_valid(value) is True


@pytest.mark.parametrize("value", ["GB83WEST12345698765432", "DE88370400440532013000"])
def test_iban_rejects_wrong_check_digits(value):
    assert iban_valid(value) is False


@pytest.mark.parametrize(
    "value", ["", "GB82", "GB82-WEST-1234-5698-7654-32", "12GB1234567890123456"]
)
def test_iban_returns_none_when_not_structurally_checkable(value):
    assert iban_valid(value) is None


def test_registry_covers_scheme_independent_checksums():
    assert has_checksum("credit_card_number")
    assert checksum_validator("credit_card_number") is luhn_valid
    assert has_checksum("iban")
    assert checksum_validator("iban") is iban_valid
    # Scheme-specific national identifiers deliberately have no validator: the
    # rule varies per region and a wrong one would score the corpus invalid.
    for field in ("national_id", "tax_id", "driver_license", "passport"):
        assert not has_checksum(field)
        assert checksum_validator(field) is None
