# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

import re
MAC_COLON_RE = re.compile('[0-9A-Fa-f]{2}(?:[:-][0-9A-Fa-f]{2}){5}')
MAC_CISCO_RE = re.compile('[0-9A-Fa-f]{4}(?:\\.[0-9A-Fa-f]{4}){2}')
