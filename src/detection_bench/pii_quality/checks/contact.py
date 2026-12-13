"""E-mail and telephone patterns, offline by policy: no DNS, no MX lookup, no network at all."""

from __future__ import annotations

import re

import tldextract

# `suffix_list_urls=()` is mandatory: otherwise every process fetches the Public Suffix List.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def registrable_suffix(host: str) -> str:
    """The Public Suffix List suffix of `host` (`co.uk` for `www.bbc.co.uk`), '' when unknown."""
    return _EXTRACT(host).suffix


# NANP numbers reserved for fiction (555-0100 through 555-0199).
FICTIONAL_NANP_RE = re.compile(r"^\+?1?[\s\-.]?\(?\d{3}\)?[\s\-.]?555[\s\-.]?01\d{2}$")

# The at/dot obfuscations of an e-mail address (`paul [at] outlook [dot] com`). The word forms must be
# whitespace-delimited, not merely word-bounded: `\bat\b` would also match the `at` inside `no-at-sign.com`.
AT_TOKEN_RE = re.compile(r"\s*(?:\[\s*at\s*\]|\(\s*at\s*\)|\{\s*at\s*\})\s*|\s+at\s+", re.IGNORECASE)
DOT_TOKEN_RE = re.compile(r"\s*(?:\[\s*dot\s*\]|\(\s*dot\s*\)|\{\s*dot\s*\})\s*|\s+dot\s+", re.IGNORECASE)
# Spacing introduced around the separators, e.g. `crossrebecca@example . com`.
SPACED_SEPARATOR_RE = re.compile(r"\s*([@.])\s*")
