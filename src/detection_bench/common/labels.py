"""The evaluation label taxonomy and the field maps between label vocabularies."""

from __future__ import annotations

from types import MappingProxyType

# GIVENNAME / SURNAME are filled separately but always annotated as the unified NAME label; ADDRESS
# is the composite span for Privasis addresses, which are single strings that cannot be split.
UNIFIED_NAME_LABEL = "NAME"
ADDRESS_LABEL = "ADDRESS"
# `date` on a source profile is inconsistent, so DATE always carries a birthdate derived from AGE.
DATE_LABEL = "DATE"
AGE_LABEL = "AGE"

# Privasis attribute keys -> target labels. Address-ish keys collapse into ADDRESS; `date` is a DOB only at
# profile level.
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
