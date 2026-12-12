# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
import re
from types import MappingProxyType
from ..pii_quality.taxonomy import Kind
from .gold_label import LABEL_KEY, SOURCE_LABEL_KEY
from .gold_prefix import VALUE_KEY
from .registry import PII_MASKING_300K_VALIDATION, PRIVASIS_ZERO_HARD, PRIVASIS_ZERO_VANILLA, REDACT_FULL
NON_PII = 'non_pii'
DOB_LABEL = Kind.DOB.name
CITY_LABEL = Kind.CITY.name
ADDRESS_LABEL = Kind.ADDRESS.name
NON_PII_300K_SOURCE_LABELS = frozenset({'BUILDING', 'STATE'})
NON_PII_REDACT_SOURCE_LABELS = frozenset({'Place_of_Birth'})
PRIVASIS_NON_POSTAL_KEY_RE = re.compile('ip_address$|date')
DIGIT_RE = re.compile('\\d')
WORD_RE = re.compile('[^\\W\\d_]{3,}')
_MONTH = '[^\\W\\d_]+\\.?'
_DAY = '(?:0?[1-9]|[12]\\d|3[01])(?:st|nd|rd|th)?\\.?'
INCOMPLETE_DOB_RE = re.compile(f'{_MONTH}/\\d{{2}}|{_MONTH}[ ,.-]+\\d{{4}}|\\d{{1,2}}[/.-]\\d{{4}}|\\d{{4}}[/.-]\\d{{1,2}}|\\d{{4}}|{_MONTH}\\s+{_DAY}|{_DAY}\\s+{_MONTH}')

def is_postal_address(value: str, source_label: str) -> bool:
    """Whether a Privasis ADDRESS value is a postal address rather than a place name, an institution or a stray key hit."""
    if PRIVASIS_NON_POSTAL_KEY_RE.search(source_label.casefold()) is not None:
        return False
    return DIGIT_RE.search(value) is not None and WORD_RE.search(value) is not None

def is_incomplete_dob(value: str) -> bool:
    """Whether a DOB value lacks its day or its year: a month and a year, a bare year, or a day and a month."""
    return INCOMPLETE_DOB_RE.fullmatch(value.strip()) is not None

def _non_pii_300k(label: str, value: str, source_label: str) -> bool:
    return source_label in NON_PII_300K_SOURCE_LABELS

def _non_pii_privasis(label: str, value: str, source_label: str) -> bool:
    return label == CITY_LABEL or (label == ADDRESS_LABEL and (not is_postal_address(value, source_label)))

def _non_pii_redact(label: str, value: str, source_label: str) -> bool:
    return source_label in NON_PII_REDACT_SOURCE_LABELS
RULE_BY_BENCHMARK: Mapping[str, Rule] = MappingProxyType({PII_MASKING_300K_VALIDATION: _non_pii_300k, PRIVASIS_ZERO_HARD: _non_pii_privasis, PRIVASIS_ZERO_VANILLA: _non_pii_privasis, REDACT_FULL: _non_pii_redact})

def annotates_non_pii(span: Mapping[str, object], benchmark: str) -> bool:
    """Whether the (anchored) gold span annotates something that is not personal data under the rules above."""
    label = str(span.get(LABEL_KEY) or '')
    value = str(span.get(VALUE_KEY) or '')
    if label == DOB_LABEL and is_incomplete_dob(value):
        return True
    rule = RULE_BY_BENCHMARK.get(benchmark)
    return rule is not None and rule(label, value, str(span.get(SOURCE_LABEL_KEY) or ''))
