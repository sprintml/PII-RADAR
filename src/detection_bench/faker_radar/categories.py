"""Mask label -> category of `pii_redaction`'s `FakePIIGenerator`, the generators `openpipe_radar` draws from.

A test pins coverage to the masker labels in `benchmarks.scope.MASK_LABELS_BY_SCRUBBER`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pii_redaction.faker_utils import FakePIIGenerator

# Presidio and piiranha mask kinds `FakePIIGenerator` has no generator for, and its `_generate_generic` fallback
# would put a literal `REPLACED_DATA_*` marker in the prose.
EXTRA_CATEGORIES = ("ip_address", "username")

# Untyped masks (scrubadub's `UNKNOWN`) are absent: they name no kind, so no category can be chosen for them.
FAKER_CATEGORY_BY_MASK_LABEL = {
    "ACCOUNT_NUMBER": "banking_number",
    # pplx's one numeric-identifier class spans bank, card and government numbers: the generic id generator.
    "ACCOUNT_OR_ID": "other_id",
    "AGE": "age",
    "BANKING_NUMBER": "banking_number",
    "CREDENTIAL": "secure_credential",
    "CREDIT_CARD": "credit_card_info",
    "DATE_OF_BIRTH": "date_of_birth",
    "DATE_TIME": "date",
    "DEMOGRAPHIC": "demographic_group",
    "DOMAIN": "domain_name",
    "DRIVERS_LICENSE": "other_id",
    "EMAIL_ADDRESS": "email_address",
    "GENDER": "gender",
    "IBAN_CODE": "banking_number",
    "ID_NUMBER": "other_id",
    "IP_ADDRESS": "ip_address",
    "LOCATION": "street_address",
    "MEDICAL_CONDITION": "medical_condition",
    # A licence number is an identifier, not a condition: it surrogates as an id.
    "MEDICAL_LICENSE": "other_id",
    "NATIONALITY": "nationality",
    "NATIONAL_ID": "personal_id",
    # Presidio's NRP is nationality / religion / political group; nationality is its dominant sense.
    "NRP": "nationality",
    "ORGANIZATION": "organization_name",
    "PASSWORD": "password",
    "PERSON": "person_name",
    "PERSONAL_ID": "personal_id",
    "PERSON_OR_HANDLE": "person_name",
    "PHONE_NUMBER": "phone_number",
    "RELIGIOUS_AFFILIATION": "religious_affiliation",
    "SECRET": "secure_credential",
    "SSN": "personal_id",
    # A URL the maskers match in prose is usually a bare host (`bank.Th`): a domain is the closer shape.
    "URL": "domain_name",
    "URL_OR_IP": "domain_name",
    "US_BANK_NUMBER": "banking_number",
    "US_DRIVER_LICENSE": "other_id",
    "US_ITIN": "personal_id",
    "US_PASSPORT": "other_id",
    "US_SSN": "personal_id",
    "USERNAME": "username",
}


def build_generator(locale: str = "en_US") -> FakePIIGenerator:
    """One `FakePIIGenerator` extended with `EXTRA_CATEGORIES`, imported lazily: it pulls torch in."""
    from pii_redaction.faker_utils import FakePIIGenerator as UpstreamGenerator

    class _ExtendedFakePIIGenerator(UpstreamGenerator):  # type: ignore[misc, valid-type]
        def __init__(self, locale: str = "en_US") -> None:
            super().__init__(locale=locale)
            # `get_fake_value` indexes `self.memory[category]` first, so a category without a bucket raises.
            for category in EXTRA_CATEGORIES:
                self.memory.setdefault(category, {})

        def _generate_ip_address(self, original: str) -> str:
            return self.faker.ipv4()

        def _generate_username(self, original: str) -> str:
            return self.faker.user_name()

    return _ExtendedFakePIIGenerator(locale=locale)
