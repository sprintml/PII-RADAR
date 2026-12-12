# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from ..common.scrubber_names import base_scrubber
from .labels import GT_KIND_BY_MASK_LABEL, PII_KINDS
_OPENPIPE_LABELS = frozenset({'AGE', 'BANKING_NUMBER', 'CREDENTIAL', 'CREDIT_CARD', 'DATE_TIME', 'DEMOGRAPHIC', 'DOMAIN', 'EMAIL_ADDRESS', 'GENDER', 'ID_NUMBER', 'LOCATION', 'MEDICAL_CONDITION', 'NATIONALITY', 'ORGANIZATION', 'PASSWORD', 'PERSON', 'PERSONAL_ID', 'PHONE_NUMBER', 'RELIGIOUS_AFFILIATION'})
MASK_LABELS_BY_SCRUBBER: Mapping[str, frozenset[str]] = MappingProxyType({'presidio': frozenset({'CREDIT_CARD', 'DATE_TIME', 'EMAIL_ADDRESS', 'IBAN_CODE', 'IP_ADDRESS', 'LOCATION', 'MEDICAL_LICENSE', 'NRP', 'PERSON', 'PHONE_NUMBER', 'URL', 'US_BANK_NUMBER', 'US_DRIVER_LICENSE', 'US_ITIN', 'US_PASSPORT', 'US_SSN'}), 'piiranha': frozenset({'ACCOUNT_NUMBER', 'CREDIT_CARD', 'DATE_OF_BIRTH', 'DRIVERS_LICENSE', 'EMAIL_ADDRESS', 'LOCATION', 'NATIONAL_ID', 'PASSWORD', 'PERSON', 'PHONE_NUMBER', 'SSN', 'USERNAME'}), 'pplx': frozenset({'ACCOUNT_OR_ID', 'DATE_TIME', 'EMAIL_ADDRESS', 'LOCATION', 'PERSON_OR_HANDLE', 'PHONE_NUMBER', 'SECRET', 'UNKNOWN', 'URL_OR_IP'}), 'scrubadub': frozenset({'CREDENTIAL', 'CREDIT_CARD', 'EMAIL_ADDRESS', 'PHONE_NUMBER', 'URL', 'USERNAME', 'US_SSN'}), 'privacy_filter': frozenset({'ACCOUNT_NUMBER', 'DATE_TIME', 'EMAIL_ADDRESS', 'LOCATION', 'PERSON', 'PHONE_NUMBER', 'SECRET', 'URL'}), 'openpipe': _OPENPIPE_LABELS, 'openpipe_regen': _OPENPIPE_LABELS})
NARROW_MASK_LABELS = frozenset({'MEDICAL_LICENSE'})
_ADDRESS_KINDS = ('ADDRESS', 'STREET', 'CITY', 'ZIPCODE', 'BUILDING_NUMBER')
_GOVERNMENT_ID_KINDS = ('SSN', 'NATIONAL_ID', 'PASSPORT', 'DRIVER_LICENSE', 'TAX_ID', 'GENERIC_ID')
_ACCOUNT_KINDS = ('ACCOUNT_NUMBER', 'IBAN', 'CREDIT_CARD')
_OTHER_IDENTIFIER_KINDS = ('USERNAME', 'IPV4', 'IPV6', 'MAC', 'PASSWORD', 'PASS', 'PIN', 'API_KEY', 'HTTP_COOKIE', 'CVV', 'LICENSE_PLATE', 'VEHICLE_IDENTIFIER', 'BIOMETRIC_IDENTIFIER')
PRIVASIS_CLEANER_KINDS = frozenset({'PERSON_NAME', *_ADDRESS_KINDS, 'COUNTRY', 'EMAIL', 'PHONE', 'DOB', *_GOVERNMENT_ID_KINDS, 'URL', *_ACCOUNT_KINDS, *_OTHER_IDENTIFIER_KINDS})
ANONYMIZER_KINDS = frozenset({'PERSON_NAME', 'ORGANIZATION', *_ADDRESS_KINDS, 'DATE', 'DOB', 'TIME', 'EMAIL', 'PHONE', *_GOVERNMENT_ID_KINDS, 'URL', *_ACCOUNT_KINDS, *_OTHER_IDENTIFIER_KINDS})
REGEN_KINDS = frozenset({'PERSON_NAME', 'SEX', 'GENDER', 'EMAIL', 'PHONE', 'DOB', 'AGE', *_ADDRESS_KINDS, 'COUNTRY', 'NATIONAL_ID', 'SSN', 'TAX_ID', 'PASSPORT', 'DRIVER_LICENSE', 'CREDIT_CARD', 'CARD_EXPIRY', 'CVV', 'IPV4', 'IPV6'})
PRIVACY_FILTER_KINDS = frozenset({'PERSON_NAME', 'USERNAME', 'EMAIL', 'PHONE', *_ADDRESS_KINDS, 'DOB', 'DATE', 'CARD_EXPIRY', 'URL', 'IPV4', 'IPV6', *_ACCOUNT_KINDS, *_GOVERNMENT_ID_KINDS, 'PASSWORD', 'PASS', 'API_KEY', 'PIN', 'HTTP_COOKIE'})
# pii_masker scope.py (0cecc09): the prompted LLMs are asked for exactly the eval's kinds; ShinrAI's model-card heads.
PROMPTED_LLM_KINDS = frozenset(PII_KINDS)
SHINRAI_KINDS = frozenset({'PERSON_NAME', *_ADDRESS_KINDS, 'ORGANIZATION', 'EMAIL', 'USERNAME', 'URL', 'PHONE', 'ACCOUNT_NUMBER', 'IBAN', 'CREDIT_CARD', 'NATIONAL_ID', 'SSN', 'TAX_ID', 'DOB', 'LICENSE_PLATE', 'IPV4', 'IPV6', 'PASSWORD', 'PASS', 'API_KEY', 'PIN', 'HTTP_COOKIE', 'GENERIC_ID'})
KINDS_BY_MASKER: Mapping[str, frozenset[str]] = MappingProxyType({'privacy_filter': PRIVACY_FILTER_KINDS, 'gemma4_e4b': PROMPTED_LLM_KINDS, 'qwen38_27b': PROMPTED_LLM_KINDS})
KINDS_BY_REWRITER: Mapping[str, frozenset[str]] = MappingProxyType({'privasis_cleaner': PRIVASIS_CLEANER_KINDS, 'privasis_cleaner_replace': PRIVASIS_CLEANER_KINDS, 'privasis_cleaner_4b': PRIVASIS_CLEANER_KINDS, 'privasis_cleaner_4b_replace': PRIVASIS_CLEANER_KINDS, 'anonymizer_0_6b': ANONYMIZER_KINDS, 'anonymizer_1_7b': ANONYMIZER_KINDS, 'anonymizer_4b': ANONYMIZER_KINDS, 'regen': REGEN_KINDS, 'regen_cosine': REGEN_KINDS, 'regen_text': REGEN_KINDS, 'regen_text_eq_fft': REGEN_KINDS, 'regen_lora64': REGEN_KINDS, 'regen_lora_eq': REGEN_KINDS, 'regen_lora_full': REGEN_KINDS, 'regen_lora_2x': REGEN_KINDS, 'regen_lora8': REGEN_KINDS, 'regen_lora8_2x': REGEN_KINDS, 'regen_lora8_10x': REGEN_KINDS, 'regen_ip_gurom': REGEN_KINDS, 'regen_final': REGEN_KINDS, 'regen_redact': REGEN_KINDS, 'gemma4_e4b_replace': PROMPTED_LLM_KINDS, 'qwen38_27b_replace': PROMPTED_LLM_KINDS, 'shinrai_pii': SHINRAI_KINDS})

def claimed_kinds(scrubber: str) -> frozenset[str]:
    base = base_scrubber(scrubber.removesuffix('_masked'))
    stated = KINDS_BY_REWRITER.get(base, KINDS_BY_MASKER.get(base))
    if stated is not None:
        return stated
    return frozenset((kind for label in MASK_LABELS_BY_SCRUBBER[base] - NARROW_MASK_LABELS for kind in GT_KIND_BY_MASK_LABEL.get(label, ())))
