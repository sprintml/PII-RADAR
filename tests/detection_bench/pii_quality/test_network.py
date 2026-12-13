"""IP, MAC and URL checks."""

import pytest

from src.detection_bench.pii_quality.registry import validate_value
from src.detection_bench.pii_quality.taxonomy import Kind
from src.detection_bench.pii_quality.verdict import Status


@pytest.mark.parametrize(
    "value, expected_status, expected_check",
    [
        ("192.521.128.402", Status.INVALID, "malformed_ipv4"),
        ("999.999.999.999", Status.INVALID, "malformed_ipv4"),
        ("10.0.0", Status.INVALID, "malformed_ipv4"),
        ("not an address", Status.INVALID, "malformed_ipv4"),
        ("8.8.8.8", Status.VALID, None),
        ("203.0.113.9", Status.SUSPECT, "reserved_scope"),
        ("192.168.0.1", Status.SUSPECT, "reserved_scope"),
        ("127.0.0.1", Status.SUSPECT, "reserved_scope"),
    ],
)
def test_ipv4(make_context, value, expected_status, expected_check):
    verdict = validate_value(value, make_context(Kind.IPV4))
    assert verdict.status is expected_status
    if expected_check is not None:
        assert expected_check in {c.name for c in verdict.checks if c.status is expected_status}


@pytest.mark.parametrize(
    "value, expected_status",
    [
        ("2606:4700:4700::1111", Status.VALID),
        ("2001:db8::1", Status.SUSPECT),
        ("::1", Status.SUSPECT),
        ("2001:zzzz::1", Status.INVALID),
    ],
)
def test_ipv6(make_context, value, expected_status):
    assert validate_value(value, make_context(Kind.IPV6)).status is expected_status


@pytest.mark.parametrize(
    "value, expected_status",
    [
        ("00:1b:44:11:3a:b7", Status.VALID),
        ("00-1B-44-11-3A-B7", Status.VALID),
        ("001b.4411.3ab7", Status.VALID),
        ("ff:ff:ff:ff:ff:ff", Status.INVALID),
        ("00:00:00:00:00:00", Status.INVALID),
        ("00:1b:44:11:3a", Status.INVALID),
        ("gg:1b:44:11:3a:b7", Status.INVALID),
    ],
)
def test_mac(make_context, value, expected_status):
    assert validate_value(value, make_context(Kind.MAC)).status is expected_status


def test_mac_records_locally_administered_bit_as_evidence():
    """Faker sets this bit at random, so its share is a generator fingerprint."""
    from src.detection_bench.pii_quality.checks.network import check_mac
    from src.detection_bench.pii_quality.verdict import ValueContext
    from datetime import date

    context = ValueContext(dataset="t", label="MAC", kind=Kind.MAC, reference_date=date(2026, 1, 1))
    evidence = {c.name: c.evidence for c in check_mac("02:1b:44:11:3a:b7", context)}
    assert evidence["mac_reserved"]["locally_administered"] == "true"


@pytest.mark.parametrize(
    "value, expected_status",
    [
        ("https://example.co.uk/path", Status.VALID),
        ("www.protonmail.com", Status.VALID),
        ("https://host.invalidtld", Status.INVALID),
        ("https://", Status.INVALID),
    ],
)
def test_url(make_context, value, expected_status):
    assert validate_value(value, make_context(Kind.URL)).status is expected_status
