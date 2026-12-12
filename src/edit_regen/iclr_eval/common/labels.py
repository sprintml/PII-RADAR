# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from types import MappingProxyType
UNIFIED_NAME_LABEL = 'NAME'
ADDRESS_LABEL = 'ADDRESS'
DATE_LABEL = 'DATE'
AGE_LABEL = 'AGE'
PRIVASIS_KEY_TO_LABEL = MappingProxyType({'email': 'EMAIL', 'email_address': 'EMAIL', 'phone_number': 'TELEPHONENUM', 'phone': 'TELEPHONENUM', 'date': DATE_LABEL, 'date_of_birth': DATE_LABEL, 'dob': DATE_LABEL, 'birth_date': DATE_LABEL, 'birthdate': DATE_LABEL, 'age': AGE_LABEL, 'passport_number': 'PASSPORTNUM', 'ssn': 'SOCIALNUM', 'social_security_number': 'SOCIALNUM', 'national_insurance_number': 'SOCIALNUM', 'driver_license_number': 'DRIVERLICENSENUM', 'drivers_license_number': 'DRIVERLICENSENUM', 'driving_license_number': 'DRIVERLICENSENUM', 'address': ADDRESS_LABEL, 'residential_address': ADDRESS_LABEL, 'home_address': ADDRESS_LABEL, 'mailing_address': ADDRESS_LABEL, 'current_address': ADDRESS_LABEL})
