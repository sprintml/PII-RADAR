# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

import re
import tldextract
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

def registrable_suffix(host: str) -> str:
    """The Public Suffix List suffix of `host` (`co.uk` for `www.bbc.co.uk`), '' when unknown."""
    return _EXTRACT(host).suffix
FICTIONAL_NANP_RE = re.compile('^\\+?1?[\\s\\-.]?\\(?\\d{3}\\)?[\\s\\-.]?555[\\s\\-.]?01\\d{2}$')
AT_TOKEN_RE = re.compile('\\s*(?:\\[\\s*at\\s*\\]|\\(\\s*at\\s*\\)|\\{\\s*at\\s*\\})\\s*|\\s+at\\s+', re.IGNORECASE)
DOT_TOKEN_RE = re.compile('\\s*(?:\\[\\s*dot\\s*\\]|\\(\\s*dot\\s*\\)|\\{\\s*dot\\s*\\})\\s*|\\s+dot\\s+', re.IGNORECASE)
SPACED_SEPARATOR_RE = re.compile('\\s*([@.])\\s*')
