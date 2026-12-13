"""Mask label -> Faker surrogate category, plus the two categories `pii_redaction` does not ship.

The maskers emit normalized labels (`src/detection_bench/pii_detect/*_detector.py`'s `DEFAULT_*_LABEL_MAPPING`
values); `pii_redaction`'s `FakePIIGenerator` is keyed by its own 20 lowercase categories. This table joins the
two, so a masker's surrogates are drawn from the same generators `openpipe_radar` uses and the two are comparable.

Coverage is the union of `benchmarks.scope.MASK_LABELS_BY_SCRUBBER` over the five maskers; a test pins it.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pii_redaction.faker_utils import FakePIIGenerator
else:  # The import pulls torch in through `pii_redaction/__init__`, so it stays out of module scope.
    FakePIIGenerator = object

# Categories this repo adds to `pii_redaction`'s set. Presidio and piiranha mask kinds `FakePIIGenerator` has no
# generator for, and its `_generate_generic` fallback would put a literal `REPLACED_DATA_*` marker in the prose.
IP_ADDRESS_CATEGORY = "ip_address"
USERNAME_CATEGORY = "username"
EXTRA_CATEGORIES = (IP_ADDRESS_CATEGORY, USERNAME_CATEGORY)

# Untyped masks (scrubadub's catch-all) name no kind, so no category can be chosen for them.
UNTYPED_MASK_LABELS = frozenset({"UNKNOWN"})

FAKER_CATEGORY_BY_MASK_LABEL = MappingProxyType(
    {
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
        "IP_ADDRESS": IP_ADDRESS_CATEGORY,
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
        # What the maskers match as a URL in prose is usually a bare host (`bank.Th`), so a domain is the
        # shape-closer surrogate than a full `https://.../` URI.
        "URL": "domain_name",
        "URL_OR_IP": "domain_name",
        "US_BANK_NUMBER": "banking_number",
        "US_DRIVER_LICENSE": "other_id",
        "US_ITIN": "personal_id",
        "US_PASSPORT": "other_id",
        "US_SSN": "personal_id",
        "USERNAME": USERNAME_CATEGORY,
    }
)


def faker_category(mask_label: str) -> str | None:
    """The Faker category a mask label surrogates as, None for an untyped or unmapped label."""
    return FAKER_CATEGORY_BY_MASK_LABEL.get(mask_label)


def build_generator(locale: str = "en_US") -> FakePIIGenerator:
    """One `FakePIIGenerator` extended with `EXTRA_CATEGORIES`, imported lazily to keep torch out of callers."""
    from pii_redaction.faker_utils import FakePIIGenerator as UpstreamGenerator

    class _ExtendedFakePIIGenerator(UpstreamGenerator):  # type: ignore[misc, valid-type]
        """`pii_redaction`'s generator plus an IP and a username generator, and memory buckets for both.

        `get_fake_value` indexes `self.memory[category]` before it looks for a generator, so a category
        without a bucket raises `KeyError` rather than falling back.
        """

        def __init__(self, locale: str = "en_US") -> None:
            super().__init__(locale=locale)
            for category in EXTRA_CATEGORIES:
                self.memory.setdefault(category, {})

        def _generate_ip_address(self, original: str) -> str:
            return self.faker.ipv4()

        def _generate_username(self, original: str) -> str:
            return self.faker.user_name()

    return _ExtendedFakePIIGenerator(locale=locale)
