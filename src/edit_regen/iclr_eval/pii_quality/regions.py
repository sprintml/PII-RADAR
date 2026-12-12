# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from types import MappingProxyType
DEFAULT_REGION_BY_LANGUAGE = MappingProxyType({'fr': 'FR', 'de': 'DE', 'it': 'IT', 'es': 'ES', 'pl': 'PL', 'cs': 'CZ', 'sk': 'SK', 'lt': 'LT', 'et': 'EE', 'sv': 'SE', 'lv': 'LV', 'hu': 'HU', 'el': 'GR', 'fi': 'FI', 'ro': 'RO', 'da': 'DK', 'sl': 'SI', 'sr': 'RS', 'hr': 'HR', 'nl': 'NL', 'pt': 'PT', 'ko': 'KR', 'vi': 'VN', 'ms': 'MY', 'zh': 'CN', 'ja': 'JP', 'id': 'ID', 'tl': 'PH', 'bg': 'BG'})
FALLBACK_REGIONS = ('US', 'GB', 'CA', 'AU', 'IN')
