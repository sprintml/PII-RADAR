# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
import re
from types import MappingProxyType
from ..pii_quality.taxonomy import Kind, kind_for
PRIVASIS_TAXONOMY_KEY = 'privasis_zero'
FINER_TAXONOMY_KEY = 'finer'
FINANCIAL_FACT_LABEL = 'FINANCIAL_FACT'
OTHER_PREFIX = 'OTHER'
PROFILE_SECTION = 'profile'
EVENT_SECTION = 'event'
_NON_LABEL_CHARS = re.compile('[^A-Z0-9]+')
PRIVASIS_KIND_BY_KEY_SUFFIX = MappingProxyType({'_email_address': Kind.EMAIL, '_email': Kind.EMAIL, '_phone_number': Kind.PHONE, '_phone': Kind.PHONE, '_fax': Kind.PHONE, '_mobile': Kind.PHONE, '_address': Kind.ADDRESS, '_ssn': Kind.SSN, '_passport_number': Kind.PASSPORT, '_license_number': Kind.DRIVER_LICENSE, '_id_number': Kind.NATIONAL_ID, '_date_of_birth': Kind.DOB, '_dob': Kind.DOB, '_birth_date': Kind.DOB, '_date': Kind.DATE, '_url': Kind.URL, '_website': Kind.URL, '_username': Kind.USERNAME, '_handle': Kind.USERNAME, '_iban': Kind.IBAN, '_account_number': Kind.ACCOUNT_NUMBER, '_zip_code': Kind.ZIPCODE, '_postal_code': Kind.ZIPCODE, '_postcode': Kind.ZIPCODE, '_age': Kind.AGE, '_name': Kind.PERSON_NAME})
_ORGANIZATION_NAME_STEMS = ('company', 'organization', 'organisation', 'employer', 'hospital', 'clinic', 'school', 'university', 'college', 'bank', 'court', 'agency', 'firm', 'business', 'institution', 'department', 'insurer', 'insurance', 'vendor', 'supplier', 'provider', 'platform', 'team', 'club', 'church', 'ngo', 'charity', 'foundation', 'ministry', 'authority', 'station', 'practice', 'pharmacy', 'hotel', 'airline', 'shop', 'store', 'restaurant', 'law_firm', 'publisher', 'network', 'brand')
_THING_NAME_STEMS = ('event', 'project', 'product', 'program', 'programme', 'course', 'drug', 'medication', 'medicine', 'file', 'document', 'report', 'case', 'policy', 'plan', 'scheme', 'award', 'prize', 'campaign', 'festival', 'conference', 'workshop', 'ceremony', 'exhibition', 'tournament', 'match', 'game', 'app', 'software', 'system', 'tool', 'device', 'vehicle', 'ship', 'boat', 'vessel', 'street', 'road', 'river', 'mountain', 'place', 'venue', 'building', 'route', 'trail', 'domain', 'server', 'database', 'dataset', 'table', 'model', 'species', 'breed', 'dish', 'recipe', 'yarn', 'color', 'colour', 'pet', 'horse', 'dog', 'cat', 'job', 'role', 'position', 'title', 'user', 'account', 'group', 'category', 'type', 'kind', 'class')

def _uppercase_label(label: str) -> str:
    """`race_ethnicity` -> `RACE_ETHNICITY`, `Credit Card` -> `CREDIT_CARD`."""
    return _NON_LABEL_CHARS.sub('_', label.strip().upper()).strip('_') or OTHER_PREFIX
_PERSON_KEYS = frozenset({'father', 'mother', 'spouse', 'husband', 'wife', 'son', 'daughter', 'brother', 'sister', 'sibling', 'partner', 'guardian', 'parent', 'child', 'next_of_kin', 'emergency_contact', 'deceased', 'beneficiary', 'applicant', 'petitioner', 'claimant', 'patient', 'employee', 'tenant', 'landlord', 'witness', 'declarant'})

def privasis_kind_by_suffix(key: str) -> Kind | None:
    """Kind implied by a free-form Privasis attribute key's suffix, or None when nothing conservative fits."""
    lowered = key.lower()
    if lowered in _PERSON_KEYS or any((lowered.endswith('_' + word) for word in _PERSON_KEYS)):
        return Kind.PERSON_NAME
    for suffix, kind in PRIVASIS_KIND_BY_KEY_SUFFIX.items():
        if not lowered.endswith(suffix):
            continue
        if kind is Kind.PERSON_NAME:
            stem = lowered[:-len(suffix)]
            if any((stem == word or stem.endswith('_' + word) for word in _ORGANIZATION_NAME_STEMS)):
                return Kind.ORGANIZATION
            if any((stem == word or stem.endswith('_' + word) for word in _THING_NAME_STEMS)):
                return None
        return kind
    return None

def eval_label(taxonomy_key: str, source_label: str, *, section: str | None=None) -> str:
    """The evaluation label of one gold span, given the dataset's taxonomy key and its own label."""
    kind = kind_for(taxonomy_key, source_label)
    if kind is not Kind.UNCHECKABLE:
        return kind.name
    if taxonomy_key == FINER_TAXONOMY_KEY:
        return FINANCIAL_FACT_LABEL
    if taxonomy_key == PRIVASIS_TAXONOMY_KEY:
        if not is_mapped(taxonomy_key, source_label):
            by_suffix = privasis_kind_by_suffix(source_label)
            if by_suffix is not None:
                return by_suffix.name
        bucket = EVENT_SECTION if section != PROFILE_SECTION else PROFILE_SECTION
        return f'{OTHER_PREFIX}_{bucket.upper()}'
    return _uppercase_label(source_label)

def is_mapped(taxonomy_key: str, source_label: str) -> bool:
    """Whether the taxonomy knows the label at all; an explicit UNCHECKABLE entry still counts as known."""
    warned: set[str] = set()
    kind_for(taxonomy_key, source_label, warned=warned)
    return not warned
GT_KIND_BY_MASK_LABEL: Mapping[str, tuple[str, ...]] = MappingProxyType({'PERSON': ('PERSON_NAME',), 'PERSON_OR_HANDLE': ('PERSON_NAME', 'USERNAME'), 'EMAIL_ADDRESS': ('EMAIL',), 'PHONE_NUMBER': ('PHONE',), 'IP_ADDRESS': ('IPV4', 'IPV6'), 'CREDIT_CARD': ('CREDIT_CARD',), 'DATE_TIME': ('DOB', 'DATE', 'TIME', 'CARD_EXPIRY'), 'DATE_OF_BIRTH': ('DOB', 'DATE'), 'LOCATION': ('ADDRESS', 'CITY', 'STREET', 'COUNTRY', 'ZIPCODE', 'BUILDING_NUMBER'), 'ZIP_CODE': ('ZIPCODE',), 'URL': ('URL',), 'DOMAIN': ('URL',), 'URL_OR_IP': ('URL', 'IPV4', 'IPV6'), 'USERNAME': ('USERNAME',), 'SSN': ('SSN',), 'US_SSN': ('SSN',), 'NATIONAL_ID': ('NATIONAL_ID', 'SSN', 'TAX_ID'), 'US_ITIN': ('TAX_ID',), 'DRIVERS_LICENSE': ('DRIVER_LICENSE',), 'US_DRIVER_LICENSE': ('DRIVER_LICENSE',), 'US_PASSPORT': ('PASSPORT',), 'PERSONAL_ID': ('NATIONAL_ID', 'SSN', 'TAX_ID', 'PASSPORT', 'DRIVER_LICENSE', 'GENERIC_ID'), 'ID_NUMBER': ('GENERIC_ID', 'NATIONAL_ID', 'ACCOUNT_NUMBER', 'PASSPORT', 'DRIVER_LICENSE', 'TAX_ID', 'SSN'), 'ACCOUNT_NUMBER': ('ACCOUNT_NUMBER', 'IBAN'), 'US_BANK_NUMBER': ('ACCOUNT_NUMBER',), 'BANKING_NUMBER': ('ACCOUNT_NUMBER', 'IBAN', 'CREDIT_CARD'), 'ACCOUNT_OR_ID': ('ACCOUNT_NUMBER', 'IBAN', 'CREDIT_CARD', 'NATIONAL_ID', 'SSN', 'TAX_ID', 'PASSPORT', 'DRIVER_LICENSE', 'GENERIC_ID'), 'IBAN_CODE': ('IBAN',), 'AGE': ('AGE',), 'ORGANIZATION': ('ORGANIZATION',), 'PASSWORD': ('PASSWORD', 'PASS'), 'CREDENTIAL': ('PASSWORD', 'PASS', 'API_KEY', 'PIN', 'HTTP_COOKIE'), 'SECRET': ('PASSWORD', 'PASS', 'API_KEY', 'PIN', 'HTTP_COOKIE'), 'MEDICAL_LICENSE': ('GENERIC_ID',), 'MEDICAL_CONDITION': ('BLOOD_TYPE',), 'NATIONALITY': ('NATIONALITY', 'COUNTRY'), 'NRP': ('NATIONALITY', 'RACE_ETHNICITY', 'RELIGIOUS_BELIEF', 'POLITICAL_VIEW'), 'RELIGIOUS_AFFILIATION': ('RELIGIOUS_BELIEF',), 'DEMOGRAPHIC': ('RACE_ETHNICITY', 'GENDER', 'SEX', 'SEXUALITY'), 'GENDER': ('GENDER', 'SEX')})
COMMON_KINDS = ('PERSON_NAME', 'EMAIL', 'PHONE', 'ADDRESS', 'STREET', 'CITY', 'ZIPCODE', 'BUILDING_NUMBER', 'DOB', 'ACCOUNT_NUMBER', 'CREDIT_CARD', 'SSN', 'NATIONAL_ID', 'PASSPORT', 'DRIVER_LICENSE', 'TAX_ID')
PII_KINDS = (*COMMON_KINDS, 'IPV4', 'IPV6')
