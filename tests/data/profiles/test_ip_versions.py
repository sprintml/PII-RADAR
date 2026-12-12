"""Render-time mixing of IPv4 and IPv6 addresses into profiles."""

import collections
import ipaddress

import pytest

from src.edit_regen.data.profiles.synthesis import IPV6_SHARE, mix_profile_ip_version
from tests.data.profiles.pool_rows import brazil_row


@pytest.fixture(scope="module")
def mixed_addresses():
    """The address of 4000 profiles that all state 8.8.4.4, after the mixing."""
    return [mix_profile_ip_version(brazil_row(profile_id=f"br_{index:05d}", ip_address="8.8.4.4"))
            ["ip_address"] for index in range(4000)]


def test_about_half_the_profiles_are_rewritten_to_ipv6_and_the_rest_are_untouched(
        mixed_addresses):
    versions = collections.Counter(ipaddress.ip_address(v).version for v in mixed_addresses)
    assert versions[6] / sum(versions.values()) == pytest.approx(IPV6_SHARE, abs=0.03)
    assert all(value == "8.8.4.4" for value in mixed_addresses
               if ipaddress.ip_address(value).version == 4)


def test_a_profiles_ip_version_and_address_are_stable_and_distinct_per_profile(mixed_addresses):
    """A person is v4 or v6 in every document, and on both sides of a pair."""
    row = brazil_row(profile_id="br_0007", ip_address="8.8.4.4")
    assert mix_profile_ip_version(row) == mix_profile_ip_version(dict(row))
    drawn = [value for value in mixed_addresses if ipaddress.ip_address(value).version == 6]
    assert len(set(drawn)) == len(drawn)


def test_every_rendered_ipv6_address_is_canonical_and_globally_routable(mixed_addresses):
    drawn = [value for value in mixed_addresses if ":" in value]
    parsed = [ipaddress.IPv6Address(value) for value in drawn]
    # RFC 5952: lowercase, no leading zeros, one `::` over the longest zero run.
    assert all(str(address) == value for address, value in zip(parsed, drawn))
    # Global unicast only, so no documentation, 6to4 or protocol-assignment
    # prefix reaches a document. `is_global` is the interpreter's own view of
    # the carve-outs `IPV6_RESERVED_PREFIXES` spells out.
    assert all(address.is_global for address in parsed)
    # Both layouts appear: a compressed zero run and all eight groups written.
    compressed = collections.Counter("::" in value for value in drawn)
    assert compressed[True] > 0 and compressed[False] > 0


def test_a_row_stating_no_ip_address_is_passed_through():
    assert "ip_address" not in mix_profile_ip_version(brazil_row())
    assert mix_profile_ip_version(brazil_row(ip_address=""))["ip_address"] == ""


def test_an_ip_mixing_needs_a_profile_id_to_be_stable():
    with pytest.raises(ValueError, match="profile_id"):
        mix_profile_ip_version({"ip_address": "8.8.4.4"})
