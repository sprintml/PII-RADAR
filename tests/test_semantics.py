"""Corpus-aware semantic validity of identifier values."""

import pytest

from src.edit_regen.evaluation.semantics import semantic_valid


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("credit_card_number", "4111 1111-1111 1111", True),
        ("credit_card_number", "4111111111111112", False),
        ("credit_card_number", "1234", None),
        ("iban", "gb82 WEST 1234 5698 7654 32", True),
        ("iban", "GB83WEST12345698765432", False),
        ("iban", "GB82-WEST-12345698765432", None),
        ("date_of_birth", "2000-02-29", True),
        ("date_of_birth", "1900-02-29", False),
        ("date_of_birth", "0000-02-28", False),
        ("date_of_birth", "12/31/2024", True),
        ("date_of_birth", "31/12/2024", True),
        ("date_of_birth", "12-31-2024", False),
        ("date_of_birth", "31.12.2024", True),
        ("date_of_birth", "29 Feb 2024", True),
        ("date_of_birth", "29 Foo 2024", False),
        ("date_of_birth", "February 29, 2023", False),
        ("date_of_birth", "29/Feb/2024", None),
        ("card_expiry", "01/00", True),
        ("card_expiry", "12/9999", True),
        ("card_expiry", "00/27", False),
        ("card_expiry", "13/27", False),
        ("cvv", "000", True),
        ("cvv", "9999", True),
        ("cvv", "12a", False),
        ("cvv", "12", None),
        ("ip_address", "0.255.10.1", True),
        ("ip_address", "256.1.2.3", False),
        ("ip_address", "01.2.3.4", False),
        ("ip_address", "2001:db8::1", True),
        ("ip_address", "2001:gg8::1", False),
        ("ip_address", "::ffff:192.168.1.255", True),
        ("ip_address", "fe80::1%eth0", None),
        ("mac_address", "01:ab:CD:12:34:56", True),
        ("mac_address", "01ab.CD12.3456", True),
        ("mac_address", "01abCD123456", True),
        ("mac_address", "01:az:CD:12:34:56", False),
        ("email", "a@b.com", True),
        ("email", "a[at]b[dot]com", True),
        ("email", "a(at)b.com", True),
        ("email", "a[xx]b.com", False),
        ("email", "a@b..com", False),
        ("email", "a@b", False),
        ("email", "@b.com", False),
        ("email", "a@b com", False),
        ("national_id", "123456789", None),
    ],
)
def test_shared_semantic_validity(field, value, expected):
    assert semantic_valid(field, value) is expected
