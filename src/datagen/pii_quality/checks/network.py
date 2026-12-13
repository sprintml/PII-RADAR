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
from .contact import check_public_suffix

# Ranges reserved for documentation and examples (RFC 5737, RFC 3849); well-formed but SUSPECT.
DOCUMENTATION_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24", "198.18.0.0/15", "2001:db8::/32")
)

MAC_COLON_RE = re.compile(r"[0-9A-Fa-f]{2}(?:[:-][0-9A-Fa-f]{2}){5}")
MAC_CISCO_RE = re.compile(r"[0-9A-Fa-f]{4}(?:\.[0-9A-Fa-f]{4}){2}")
ALLOWED_URL_SCHEMES = frozenset({"http", "https", "ftp", "ftps"})
# The `ipaddress` properties that mark an address unable to identify a real host, in report order.
_RESERVED_SCOPES = ("private", "loopback", "link_local", "multicast", "reserved", "unspecified")


@register(Kind.IPV4, Kind.IPV6)
def check_ip(value: str, context: ValueContext) -> Sequence[CheckResult]:
    """Parse the address, then flag scopes that cannot identify a real host without calling them malformed."""
    version = "ipv4" if context.kind is Kind.IPV4 else "ipv6"
    try:
        address = (ipaddress.IPv4Address if version == "ipv4" else ipaddress.IPv6Address)(normalize_text(value).strip())
    except ValueError as error:
        return [CheckResult(f"malformed_{version}", Status.INVALID, str(error))]
    checks = [CheckResult(f"malformed_{version}", Status.VALID)]
    for network in DOCUMENTATION_NETWORKS:
        if address.version == network.version and address in network:
            evidence = {"network": str(network)}
            return [*checks, CheckResult("reserved_scope", Status.SUSPECT, "documentation range", evidence)]
    flagged = [scope for scope in _RESERVED_SCOPES if getattr(address, f"is_{scope}")]
    if flagged:
        return [*checks, CheckResult("reserved_scope", Status.SUSPECT, ", ".join(flagged))]
    return [*checks, CheckResult("reserved_scope", Status.VALID)]


@register(Kind.MAC)
def check_mac(value: str, context: ValueContext) -> Sequence[CheckResult]:
    text = normalize_text(value).strip()
    if not (MAC_COLON_RE.fullmatch(text) or MAC_CISCO_RE.fullmatch(text)):
        return [CheckResult("mac_format", Status.INVALID, "not a MAC address")]
    octets = bytes.fromhex(re.sub(r"[^0-9A-Fa-f]", "", text))
    checks = [CheckResult("mac_format", Status.VALID)]
    if all(byte == 0x00 for byte in octets):
        return [*checks, CheckResult("mac_reserved", Status.INVALID, "all-zero address")]
    if all(byte == 0xFF for byte in octets):
        return [*checks, CheckResult("mac_reserved", Status.INVALID, "broadcast address")]
    # The locally-administered bit is a generator fingerprint, not a defect.
    locally_administered = str(bool(octets[0] & 0b10)).lower()
    return [*checks, CheckResult("mac_reserved", Status.VALID, evidence={"locally_administered": locally_administered})]


@register(Kind.URL)
def check_url(value: str, context: ValueContext) -> Sequence[CheckResult]:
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
