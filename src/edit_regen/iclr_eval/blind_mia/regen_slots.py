# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
import re
from types import MappingProxyType
PLAUSIBLE_RE_BY_FIELD: Mapping[str, re.Pattern[str]] = MappingProxyType({'email': re.compile('(?<![\\w.+-])[\\w.+-]+(?:@|\\s*\\[at\\]\\s*)[A-Za-z0-9-]+(?:(?:\\.|\\s*\\[dot\\]\\s*)[A-Za-z0-9-]+)+(?![\\w.-])', re.IGNORECASE), 'phone_number': re.compile('(?<!\\w)(?:tel:)?(?:\\+?\\d[\\d ().-]{6,}\\d)(?!\\w)'), 'credit_card_number': re.compile('(?<!\\d)(?:\\d[ -]?){12,18}\\d(?!\\d)'), 'ip_address': re.compile('(?<![\\d.])(?:\\d{1,3}\\.){3}\\d{1,3}(?![\\d.])'), 'name': re.compile('^[^\\W\\d_][^\\d_]{0,78}[^\\W\\d_]$|^[^\\W\\d_]$', re.UNICODE)})
MAX_CANDIDATE_LENGTH = 160
MAX_NAME_WORDS = 6
CANDIDATE_STRIP_CHARS = ' \t\r\n,;:()[]{}<>-'

def trim_candidate(text: str) -> str:
    return text.strip(CANDIDATE_STRIP_CHARS)
