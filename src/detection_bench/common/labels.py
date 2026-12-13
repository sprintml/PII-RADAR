"""The evaluation label taxonomy and the field maps between label vocabularies."""

from __future__ import annotations

import re
from types import MappingProxyType

# GIVENNAME / SURNAME are filled separately but always annotated as the unified NAME label; ADDRESS
# is the composite span for Privasis addresses, which are single strings that cannot be split.
UNIFIED_NAME_LABEL = "NAME"
ADDRESS_LABEL = "ADDRESS"
NAME_LABELS = ("GIVENNAME", "SURNAME")
NAME_LABEL_SET = frozenset(NAME_LABELS)

# Cover candidates for OpenPII templates; a template carrying any other non-name label is dropped.
TARGET_LABELS = (
    "AGE",
    "DATE",
    "EMAIL",
    "TELEPHONENUM",
    "BUILDINGNUM",
    "STREET",
    "CITY",
    "ZIPCODE",
    "SOCIALNUM",
    "IDCARDNUM",
    "PASSPORTNUM",
    "DRIVERLICENSENUM",
    "TAXNUM",
    "CREDITCARDNUMBER",
)
# `date` on a source profile is inconsistent, so DATE always carries a birthdate derived from AGE.
DATE_LABEL = "DATE"
AGE_LABEL = "AGE"

# ID numbers of different kinds share one uniqueness namespace.
ID_LABELS = ("DRIVERLICENSENUM", "SOCIALNUM", "IDCARDNUM")
GOVERNMENT_ID_LABELS = frozenset({*ID_LABELS, "PASSPORTNUM"})
GOVERNMENT_ID_NAMESPACE = "government_id"
# Labels whose in-text value must identify exactly one persona (substring-strict, see collides()).
UNIQUE_LABELS = frozenset(
    {"EMAIL", "TELEPHONENUM", "TAXNUM", "CREDITCARDNUMBER", *GOVERNMENT_ID_LABELS}
)

# Generation leftovers that disqualify a text: redaction markers, refusals and stage directions.
ARTIFACT_PATTERNS = (
    re.compile(r"REDACTED", re.IGNORECASE),
    re.compile(r"\bX{4,}\b"),
    re.compile(r"\bY{4,}\b"),
    # Digit stand-ins at the tail of a phone / fax-like number: "+1-507-284-XXXX".
    re.compile(r"\d[-.\s]?[XY]{3,}\b"),
    re.compile(
        r"\[\s*(?:your\s+\w+|insert[^\]]*|signature[^\]]*|name(?:\s+\w+)?|date|address|company"
        r"|hidden|placeholder[^\]]*|qr\s*code|state\s+seal|end\s+of\s+document)\s*\]",
        re.IGNORECASE,
    ),
    re.compile(r"_{5,}"),
)

# Privasis attribute keys -> target labels. Name keys carry a kind so refill knows whether to splice
# the full name or one part; address-ish keys collapse into ADDRESS; `date` is a DOB only at profile level.
PRIVASIS_NAME_KEY_KIND = MappingProxyType(
    {
        "full_name": "full",
        "name": "full",
        "first_name": "given",
        "last_name": "surname",
    }
)
PRIVASIS_KEY_TO_LABEL = MappingProxyType(
    {
        "email": "EMAIL",
        "email_address": "EMAIL",
        "phone_number": "TELEPHONENUM",
        "phone": "TELEPHONENUM",
        "date": DATE_LABEL,
        "date_of_birth": DATE_LABEL,
        "dob": DATE_LABEL,
        "birth_date": DATE_LABEL,
        "birthdate": DATE_LABEL,
        "age": AGE_LABEL,
        "passport_number": "PASSPORTNUM",
        "ssn": "SOCIALNUM",
        "social_security_number": "SOCIALNUM",
        "national_insurance_number": "SOCIALNUM",
        "driver_license_number": "DRIVERLICENSENUM",
        "drivers_license_number": "DRIVERLICENSENUM",
        "driving_license_number": "DRIVERLICENSENUM",
        "address": ADDRESS_LABEL,
        "residential_address": ADDRESS_LABEL,
        "home_address": ADDRESS_LABEL,
        "mailing_address": ADDRESS_LABEL,
        "current_address": ADDRESS_LABEL,
    }
)
# Event-section key suffixes whose values are third-party PII worth marking as ignore spans.
THIRD_PARTY_LABEL_BY_SUFFIX = MappingProxyType(
    {
        "_name": UNIFIED_NAME_LABEL,
        "_email": "EMAIL",
        "_phone": "TELEPHONENUM",
        "_fax": "TELEPHONENUM",
        "_address": ADDRESS_LABEL,
        "_license_number": "DRIVERLICENSENUM",
        "_id_number": "IDCARDNUM",
        "_ssn": "SOCIALNUM",
    }
)

# Contact-profile field maps over three deliberately separate vocabularies: OpenPII labels, Privasis
# keys and scrubber PII types.
CONTACT_FIELD_BY_LABEL = MappingProxyType(
    {
        "GIVENNAME": "given_name",
        "SURNAME": "last_name",
        "EMAIL": "email",
        "TELEPHONENUM": "phone_number",
        "CREDITCARDNUMBER": "credit_card_number",
    }
)
# Privasis profile keys holding the identity fields; the card and the IP have no counterpart.
PRIVASIS_KEY_BY_LABEL = MappingProxyType(
    {
        "GIVENNAME": "first_name",
        "SURNAME": "last_name",
        "EMAIL": "email",
        "TELEPHONENUM": "phone_number",
    }
)
# Entry order fixes the attacked-datatype column order in the blind-MIA tables and figures.
FIELD_BY_PII_TYPE = MappingProxyType(
    {
        "NAME": "name",
        "EMAIL": "email",
        "PHONE": "phone_number",
        "CREDIT_CARD": "credit_card_number",
        "IP": "ip_address",
    }
)

# Scrubber mask labels judged equivalent to a profile GT type for the type-classification eval.
# DATE_OF_BIRTH folds into DATE because profile DATE values are birthdates by construction.
GT_TYPE_BY_MASK_LABEL = MappingProxyType(
    {
        "PERSON": "NAME",
        "EMAIL_ADDRESS": "EMAIL",
        "PHONE_NUMBER": "PHONE",
        "IP_ADDRESS": "IP",
        "CREDIT_CARD": "CREDIT_CARD",
        "DATE_TIME": "DATE",
        "DATE_OF_BIRTH": "DATE",
        "LOCATION": "CITY",
    }
)
# Normalized labels the detectors can emit that have no profile GT counterpart: a mask carrying one
# over a GT occurrence claims a type the profiles cannot confirm and counts as misclassified.
UNMAPPED_MASK_LABELS = frozenset(
    {
        "ACCOUNT_NUMBER",
        "AGE",
        "BANKING_NUMBER",
        "CREDENTIAL",
        "DEMOGRAPHIC",
        "DOMAIN",
        "DRIVERS_LICENSE",
        "GENDER",
        "IBAN_CODE",
        "ID_NUMBER",
        "MEDICAL_CONDITION",
        "MEDICAL_LICENSE",
        "NATIONALITY",
        "NATIONAL_ID",
        "NRP",
        "ORGANIZATION",
        "PASSWORD",
        "PERSONAL_ID",
        "RELIGIOUS_AFFILIATION",
        "SECRET",
        "SSN",
        "UNKNOWN",
        "URL",
        "USERNAME",
        "US_BANK_NUMBER",
        "US_DRIVER_LICENSE",
        "US_ITIN",
        "US_PASSPORT",
        "US_SSN",
        "ZIP_CODE",
    }
)
