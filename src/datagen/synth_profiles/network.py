"""IP and MAC addresses.

The IPv4 column is an injective decode of the global index over the clean unicast space, so it is
unique by construction. MAC OUIs come from real IEEE registrations, which keeps the
locally-administered bit clear as a real card's would be.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Sequence

import numpy as np

from . import tables
from .rng import feistel, feistel_key

# The IANA global-unicast range `2000::/3`; everything outside it is reported SUSPECT.
GLOBAL_UNICAST_PREFIX = 0x2000 << 112
GLOBAL_UNICAST_BITS = 125
# RFC 3849 documentation prefix.
DOCUMENTATION_V6 = ipaddress.ip_network("2001:db8::/32")

MAC_SEPARATOR = ":"

# IPv4 blocks an issued address must never land in: IANA special-purpose entries plus `224.0.0.0/3`.
_EXCLUDED_V4 = tuple(
    ipaddress.ip_network(cidr)
    for cidr in (
        "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16",
        "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24", "192.31.196.0/24", "192.52.193.0/24",
        "192.88.99.0/24", "192.168.0.0/16", "192.175.48.0/24", "198.18.0.0/15",
        "198.51.100.0/24", "203.0.113.0/24", "224.0.0.0/3",
    )
)


def _clean_v4_intervals() -> tuple[tuple[int, int], ...]:
    """Disjoint `[start, end)` integer ranges covering the plain global-unicast IPv4 space."""
    exclusions = sorted(
        (int(network.network_address), int(network.broadcast_address) + 1)
        for network in _EXCLUDED_V4
    )
    intervals: list[tuple[int, int]] = []
    cursor = 0
    for start, end in exclusions:
        if start > cursor:
            intervals.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < 1 << 32:
        intervals.append((cursor, 1 << 32))
    return tuple(intervals)


CLEAN_V4_INTERVALS = _clean_v4_intervals()
CLEAN_V4_SPACE = sum(end - start for start, end in CLEAN_V4_INTERVALS)


def ipv4_for(index: int, *, seed: object = 0, key_parts: Sequence[object] = ()) -> str:
    """The `index`-th globally routable unicast IPv4 address, unique in `index` by construction.

    `key_parts` salts the permutation so a second set drawn from the same space (the Mockaroo
    enrichment) never reissues the synth build's addresses.
    """
    offset = feistel(index % CLEAN_V4_SPACE, feistel_key(seed, "ipv4", *key_parts), CLEAN_V4_SPACE)
    for start, end in CLEAN_V4_INTERVALS:
        width = end - start
        if offset < width:
            return str(ipaddress.IPv4Address(start + offset))
        offset -= width
    raise RuntimeError("ipv4 interval decode fell off the clean space")


def ipv6_for(rng: np.random.Generator) -> str:
    """A globally routable IPv6 address, in the compressed form `ipaddress` prints."""
    while True:
        suffix = int(rng.integers(0, 1 << 62)) << 63 | int(rng.integers(0, 1 << 63))
        address = ipaddress.IPv6Address(GLOBAL_UNICAST_PREFIX | (suffix & ((1 << GLOBAL_UNICAST_BITS) - 1)))
        if address in DOCUMENTATION_V6 or not address.is_global:
            continue
        return str(address)


def mac_for(rng: np.random.Generator) -> str:
    """A MAC address whose first three octets are a real IEEE registration."""
    oui = tables.OUI_PREFIXES[int(rng.integers(0, len(tables.OUI_PREFIXES)))]
    tail = [f"{int(octet):02x}" for octet in rng.integers(0, 256, size=3)]
    return f"{oui.lower()}{MAC_SEPARATOR}{MAC_SEPARATOR.join(tail)}"


def format_mac(value: str, style: str) -> str:
    """Colon, hyphen, Cisco dotted, or uppercase -- the spellings `check_mac` accepts."""
    octets = value.replace("-", ":").replace(".", "").split(":")
    if style == "hyphen":
        return "-".join(octets)
    if style == "cisco":
        flat = "".join(octets)
        return ".".join(flat[i : i + 4] for i in range(0, len(flat), 4))
    if style == "upper":
        return ":".join(octets).upper()
    return ":".join(octets)
