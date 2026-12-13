"""MAC address patterns: colon or hyphen separated octets, and Cisco's dotted quads."""

from __future__ import annotations

import re

MAC_COLON_RE = re.compile(r"[0-9A-Fa-f]{2}(?:[:-][0-9A-Fa-f]{2}){5}")
MAC_CISCO_RE = re.compile(r"[0-9A-Fa-f]{4}(?:\.[0-9A-Fa-f]{4}){2}")
