# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

import re
ZIPCODE_RE = re.compile('[A-Za-z0-9][A-Za-z0-9 \\-]{0,8}[A-Za-z0-9]')
IDENTIFIER_RE = re.compile('[A-Za-z0-9][A-Za-z0-9 .\\-/]{2,30}[A-Za-z0-9]')
MIN_PHONE_DIGITS = 7
MAX_PHONE_DIGITS = 20
CREDITCARD_DIGIT_RANGE = (12, 19)
MAX_AGE_VALUE = 120
