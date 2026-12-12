# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

PRIVASIS_DATE_FORMATS = ('%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y', '%d.%m.%Y', '%B %d, %Y', '%d %B %Y', '%b %d, %Y')
PARSE_DATE_FORMATS = (*PRIVASIS_DATE_FORMATS, '%d-%m-%Y', '%m-%d-%Y', '%Y/%m/%d', '%Y.%m.%d', '%d %b %Y', '%B %d %Y', '%d/%m/%y', '%m/%d/%y')
