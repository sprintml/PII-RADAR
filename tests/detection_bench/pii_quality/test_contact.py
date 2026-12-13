"""Email and telephone checks."""

import pytest

from src.detection_bench.pii_quality.checks.contact import deobfuscate_email
from src.detection_bench.pii_quality.registry import validate_value
from src.detection_bench.pii_quality.taxonomy import Kind
from src.detection_bench.pii_quality.verdict import Status


@pytest.mark.parametrize(
    "value, expected_status, expected_check",
    [
        ("DBR@protonmail.com", Status.VALID, None),
        ("andamyanliev@tutanota.com", Status.VALID, None),
        ("first.last@sub.example.co.uk", Status.VALID, None),
        # RFC 2606 reserved: well-formed, but a placeholder rather than an address.
        ("zandel59@example.com", Status.SUSPECT, "reserved_domain"),
        ("someone@domain.com", Status.SUSPECT, "reserved_domain"),
        ("someone@host.localhost", Status.SUSPECT, "tld_known"),
        # Definitively malformed.
        ("x@y.invalidtld", Status.INVALID, "tld_known"),
        ("a..b@example.org", Status.INVALID, "email_syntax"),
        ("no-at-sign.com", Status.INVALID, "email_syntax"),
        ("@nolocal.com", Status.INVALID, "email_syntax"),
    ],
)
def test_email(make_context, value, expected_status, expected_check):
    verdict = validate_value(value, make_context(Kind.EMAIL))
    assert verdict.status is expected_status
    if expected_check is not None:
        assert expected_check in {c.name for c in verdict.checks if c.status is expected_status}


def test_email_check_never_touches_the_network():
    """The PSL snapshot must be used offline, or 32 shards would each fetch it."""
    from src.detection_bench.pii_quality.checks.contact import _EXTRACT

    assert _EXTRACT.suffix_list_urls == ()


@pytest.mark.parametrize(
    "value, region, expected_status",
    [
        ("+49 30 901820", "DE", Status.VALID),
        ("(773) 243-2086", "US", Status.VALID),
        ("+44 20 7946 0958", "GB", Status.VALID),
        # Reserved for fiction; Privasis profiles use this block heavily.
        ("+1-212-555-0142", "US", Status.SUSPECT),
        # Not a phone number in any candidate region.
        ("000000000", "US", Status.INVALID),
        ("12", "US", Status.INVALID),
    ],
)
def test_phone(make_context, value, region, expected_status):
    assert validate_value(value, make_context(Kind.PHONE, region=region)).status is expected_status


def test_phone_valid_in_another_region_is_suspect_not_invalid(make_context):
    """The English pools are locale-mixed, so a foreign-but-real number is not a defect."""
    verdict = validate_value("+44 20 7946 0958", make_context(Kind.PHONE, region="US"))
    assert verdict.status is Status.SUSPECT
    assert "phone_valid" in {c.name for c in verdict.checks if c.status is Status.SUSPECT}


@pytest.mark.parametrize(
    "value",
    [
        "paulmorales [AT] outlook.com",
        "crossrebecca@gmail . com",
        "bpmgy190 @ gmail.com",
        "joshua dot schwartz at hotmail dot com",
        # The exact styles `profile_values.AT_TOKEN_BY_STYLE` emits.
        "ada.lovelace[at]protonmail.com",
        "ada.lovelace [at] protonmail.com",
        "ada [at] proton [dot] me",
    ],
)
def test_obfuscated_addresses_are_valid(make_context, value):
    """An obfuscated address is still a correct address.

    This repo writes them on purpose (`profile_values.AT_TOKEN_BY_STYLE`), and roberta-pii-synth
    uses them throughout. The value is
    de-obfuscated and judged on the address underneath.
    """
    verdict = validate_value(value, make_context(Kind.EMAIL))
    assert verdict.status is Status.VALID
    assert "email_obfuscated" in {c.name for c in verdict.checks}


@pytest.mark.parametrize("value", ["not an address", "@@@", "just some words here", "no-at-sign.com"])
def test_genuinely_malformed_addresses_stay_invalid(make_context, value):
    assert validate_value(value, make_context(Kind.EMAIL)).status is Status.INVALID


def test_deobfuscation_does_not_hide_a_reserved_domain(make_context):
    """The recovered address is judged in full, so `example.com` still surfaces underneath."""
    verdict = validate_value("crossrebecca [at] example [dot] com", make_context(Kind.EMAIL))
    assert verdict.status is Status.SUSPECT
    assert {"email_obfuscated", "reserved_domain"} <= {c.name for c in verdict.checks}


def test_deobfuscation_records_the_recovered_address(make_context):
    verdict = validate_value("ada [at] proton [dot] me", make_context(Kind.EMAIL))
    recovered = {c.name: c.evidence for c in verdict.checks}["email_obfuscated"]["recovered"]
    assert recovered == "ada@proton.me"


@pytest.mark.parametrize(
    "value",
    ["동궁@yahoo.com", "愛令@tutanota.com", "み27@aol.com", "TTĐLB@outlook.com", "Παύλος@gmail.com"],
)
def test_internationalized_addresses_are_valid(make_context, value):
    """RFC 6531 addresses are legal; rejecting them retires real data, and only in non-Latin scripts."""
    verdict = validate_value(value, make_context(Kind.EMAIL, label="EMAIL"))
    assert verdict.status is Status.VALID
    assert "email_international" in {c.name for c in verdict.checks}


def test_an_international_address_still_gets_its_domain_checked(make_context):
    verdict = validate_value("동궁@example.com", make_context(Kind.EMAIL, label="EMAIL"))
    assert verdict.status is Status.SUSPECT
    assert "reserved_domain" in {c.name for c in verdict.checks if c.status is Status.SUSPECT}


@pytest.mark.parametrize(
    "value, recovered",
    [
        ("paulmorales [AT] outlook.com", "paulmorales@outlook.com"),
        ("crossrebecca@example . com", "crossrebecca@example.com"),
        ("bpmgy190 @ gmail.com", "bpmgy190@gmail.com"),
        ("joshua dot schwartz at hotmail dot com", "joshua.schwartz@hotmail.com"),
        ("destiny36 AT example.com", "destiny36@example.com"),
        ("morrisonstephen[at]example.org", "morrisonstephen@example.org"),
        ("jizap208 (at) hotmail.com", "jizap208@hotmail.com"),
    ],
)
def test_every_obfuscation_style_in_the_corpora_is_recovered(value, recovered):
    assert deobfuscate_email(value)[0] == recovered
