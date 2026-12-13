"""IP address, MAC address and URL checks."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Sequence
from urllib.parse import urlsplit

from ...common.value_patterns import normalize_text

from ..registry import register
from ..taxonomy import Kind
from ..verdict import CheckResult, Status, ValueContext

# Ranges reserved for documentation and examples (RFC 5737, RFC 3849); well-formed but SUSPECT.
DOCUMENTATION_NETWORKS = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("2001:db8::/32"),
)

MAC_COLON_RE = re.compile(r"[0-9A-Fa-f]{2}(?:[:-][0-9A-Fa-f]{2}){5}")
MAC_CISCO_RE = re.compile(r"[0-9A-Fa-f]{4}(?:\.[0-9A-Fa-f]{4}){2}")
ALLOWED_URL_SCHEMES = frozenset({"http", "https", "ftp", "ftps"})


def _address_scope(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> CheckResult:
    """Flag addresses that cannot identify a real host, without calling them malformed."""
    for network in DOCUMENTATION_NETWORKS:
        if address.version == network.version and address in network:
            return CheckResult(
                "reserved_scope", Status.SUSPECT, "documentation range", {"network": str(network)}
            )
    scopes = {
        "private": address.is_private,
        "loopback": address.is_loopback,
        "link_local": address.is_link_local,
        "multicast": address.is_multicast,
        "reserved": address.is_reserved,
        "unspecified": address.is_unspecified,
    }
    flagged = [name for name, hit in scopes.items() if hit]
    if flagged:
        return CheckResult("reserved_scope", Status.SUSPECT, ", ".join(flagged))
    return CheckResult("reserved_scope", Status.VALID)


@register(Kind.IPV4)
def check_ipv4(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    try:
        address = ipaddress.IPv4Address(text)
    except ValueError as error:
        return [CheckResult("malformed_ipv4", Status.INVALID, str(error))]
    return [CheckResult("malformed_ipv4", Status.VALID), _address_scope(address)]


@register(Kind.IPV6)
def check_ipv6(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    try:
        address = ipaddress.IPv6Address(text)
    except ValueError as error:
        return [CheckResult("malformed_ipv6", Status.INVALID, str(error))]
    return [CheckResult("malformed_ipv6", Status.VALID), _address_scope(address)]


@register(Kind.MAC)
def check_mac(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    if not (MAC_COLON_RE.fullmatch(text) or MAC_CISCO_RE.fullmatch(text)):
        return [CheckResult("mac_format", Status.INVALID, "not a MAC address")]
    octets = bytes.fromhex(re.sub(r"[^0-9A-Fa-f]", "", text))
    checks = [CheckResult("mac_format", Status.VALID)]
    if all(byte == 0x00 for byte in octets):
        checks.append(CheckResult("mac_reserved", Status.INVALID, "all-zero address"))
    elif all(byte == 0xFF for byte in octets):
        checks.append(CheckResult("mac_reserved", Status.INVALID, "broadcast address"))
    else:
        # The locally-administered bit is a generator fingerprint, not a defect.
        locally_administered = bool(octets[0] & 0b10)
        checks.append(
            CheckResult(
                "mac_reserved",
                Status.VALID,
                evidence={"locally_administered": str(locally_administered).lower()},
            )
        )
    return checks


@register(Kind.URL)
def check_url(value: str, context: ValueContext) -> Sequence[CheckResult]:
    from .contact import check_public_suffix

    text = normalize_text(value).strip()
    # A scheme is `://`, not `//`: `example.com//path` is not an absolute URL.
    candidate = text if "://" in text else f"https://{text}"
    try:
        parts = urlsplit(candidate)
    except ValueError as error:
        return [CheckResult("url_parse", Status.INVALID, str(error))]
    if not parts.netloc:
        return [CheckResult("url_parse", Status.INVALID, "no host")]
    if parts.scheme not in ALLOWED_URL_SCHEMES:
        return [CheckResult("url_parse", Status.SUSPECT, f"unusual scheme {parts.scheme!r}")]
    host = parts.netloc.rsplit("@", 1)[-1].split(":", 1)[0]
    return [CheckResult("url_parse", Status.VALID), check_public_suffix(host)]
