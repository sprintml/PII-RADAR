"""Placeholder vocabulary: the template types and versions, the kept labels, the OpenPII label maps, and the kept
labels v2 renders as placeholders. The Privasis key classification is `privasis_keys`."""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

EMAIL = "EMAIL"
PHONE = "PHONE"
FULL_NAME = "FULL_NAME"
GIVEN_NAME = "GIVEN_NAME"
SURNAME = "SURNAME"
ADDRESS = "ADDRESS"
ADDRESS_STREET = "ADDRESS_STREET"
ADDRESS_BUILDINGNUM = "ADDRESS_BUILDINGNUM"
ADDRESS_CITY = "ADDRESS_CITY"
ADDRESS_STATE = "ADDRESS_STATE"
ADDRESS_ZIPCODE = "ADDRESS_ZIPCODE"
ADDRESS_COUNTRY = "ADDRESS_COUNTRY"
DOB = "DOB"
DATE = "DATE"
CREDIT_CARD = "CREDIT_CARD"
DRIVER_LICENSE = "DRIVER_LICENSE"
TAX_ID = "TAX_ID"
NATIONAL_ID = "NATIONAL_ID"
PASSPORT = "PASSPORT"
# v2 (2026-10-06): values the v1 build kept verbatim, now placeholders a profile field can stand behind.
USERNAME = "USERNAME"
URL = "URL"
OCCUPATION = "OCCUPATION"
EMPLOYER = "EMPLOYER"
ORGANIZATION = "ORGANIZATION"
GENERIC_ID = "GENERIC_ID"
ACCOUNT_NUMBER = "ACCOUNT_NUMBER"
IBAN = "IBAN"

NAME_TYPES = (FULL_NAME, GIVEN_NAME, SURNAME)
NAME_TYPE_SET = frozenset(NAME_TYPES)
ADDRESS_TYPES = (ADDRESS, ADDRESS_STREET, ADDRESS_BUILDINGNUM, ADDRESS_CITY, ADDRESS_STATE, ADDRESS_ZIPCODE,
                 ADDRESS_COUNTRY)
ADDRESS_TYPE_SET = frozenset(ADDRESS_TYPES)
DATE_TYPE_SET = frozenset({DOB, DATE})
# The 19 types of the v1 build; code reading a v1 dataset should check placeholders against these.
TEMPLATE_TYPES_V1 = (EMAIL, PHONE, *NAME_TYPES, *ADDRESS_TYPES, DOB, DATE, CREDIT_CARD, DRIVER_LICENSE, TAX_ID,
                     NATIONAL_ID, PASSPORT)
# Appended, so every v1 type keeps its position.
TEMPLATE_TYPES = (*TEMPLATE_TYPES_V1, USERNAME, URL, OCCUPATION, EMPLOYER, ORGANIZATION, GENERIC_ID, ACCOUNT_NUMBER,
                  IBAN)
TEMPLATE_TYPE_SET = frozenset(TEMPLATE_TYPES)
# v1 (2026-09-10) is the 19 types; v2 (2026-10-06) added the promoted types; v3 (2026-10-07) masks every spelling
# of a located number and gives every span a `value_id`, with the same 27 types. v1 and v2 builds stay reproducible
# with `version=TEMPLATE_VERSION_V1` / `TEMPLATE_VERSION_V2`.
TEMPLATE_VERSION_V1 = 1
TEMPLATE_VERSION_V2 = 2
TEMPLATE_VERSION_V3 = 3
TEMPLATE_VERSION = TEMPLATE_VERSION_V3
PLACEHOLDER_FORMAT = "<{type}>"
PLACEHOLDER_RE = re.compile(r"<([A-Z_]+)>")

# One value string claimed under keys of different types keeps the earliest type here.
TYPE_PRECEDENCE = (EMAIL, PHONE, CREDIT_CARD, PASSPORT, DRIVER_LICENSE, TAX_ID, NATIONAL_ID, DOB, DATE, ADDRESS,
                   ADDRESS_STREET, ADDRESS_BUILDINGNUM, ADDRESS_ZIPCODE, ADDRESS_CITY, ADDRESS_STATE, ADDRESS_COUNTRY,
                   FULL_NAME, GIVEN_NAME, SURNAME)
RANK_BY_TYPE = MappingProxyType({type_name: rank for rank, type_name in enumerate(TYPE_PRECEDENCE)})
KEPT_RANK = len(TYPE_PRECEDENCE)

# Out-of-list kinds that are located like v1 kept values; those in `PROMOTED_TYPE_BY_KEPT_LABEL` are rendered as
# placeholders since v2, the rest stay verbatim (`kept_pii`). The Gretel and Privy adapters name their own kept labels.
KEPT_AGE = "AGE"
KEPT_SEX = "SEX"
KEPT_USERNAME = "USERNAME"
KEPT_URL = "URL"
KEPT_NATIONALITY = "NATIONALITY"
KEPT_OCCUPATION = "OCCUPATION"
KEPT_ORGANIZATION = "ORGANIZATION"
KEPT_IP_ADDRESS = "IP_ADDRESS"
KEPT_LICENSE_NUMBER = "LICENSE_NUMBER"
KEPT_GENERIC_ID = "GENERIC_ID"
# Bank identifiers were kept verbatim in v1 by decision (2026-09-10); v2 (2026-10-06) masks them for the profile IBAN.
KEPT_ACCOUNT_NUMBER = "ACCOUNT_NUMBER"
KEPT_IBAN = "IBAN"

# v3: numbers whose other spellings in the same text are masked too (`+1-415-742-9385` and `4157429385`), so no
# copy of a masked value survives next to its placeholder. Event dates are left out by decision (2026-10-07).
RESPELLED_TYPES = frozenset({PHONE, CREDIT_CARD, NATIONAL_ID, TAX_ID, PASSPORT, DRIVER_LICENSE, DOB})
# The kept labels behind the promoted identifier placeholders; v2 searched them only literally.
RESPELLED_KEPT_LABELS = frozenset({KEPT_GENERIC_ID, KEPT_LICENSE_NUMBER, KEPT_ACCOUNT_NUMBER, KEPT_IBAN})
RESPELLED_PLACEHOLDER_TYPES = RESPELLED_TYPES | {GENERIC_ID, ACCOUNT_NUMBER, IBAN}

# OpenPII labels -> template types; labels absent here are exported verbatim under their own label. v1 maps only
# onto the 19 v1 types.
TYPE_BY_OPENPII_LABEL_V1: Mapping[str, str] = MappingProxyType({
    "GIVENNAME": GIVEN_NAME, "MIDDLENAME": GIVEN_NAME, "SURNAME": SURNAME, "DOCTORNAME": FULL_NAME,
    "PATIENTNAME": FULL_NAME, "EMAIL": EMAIL, "TELEPHONENUM": PHONE, "STREET": ADDRESS_STREET,
    "BUILDINGNUM": ADDRESS_BUILDINGNUM, "CITY": ADDRESS_CITY, "STATE": ADDRESS_STATE, "ZIPCODE": ADDRESS_ZIPCODE,
    "COUNTRY": ADDRESS_COUNTRY, "SECADDRESS": ADDRESS, "DATE": DATE, "DATEOFBIRTH": DOB, "BOD": DOB,
    "CREDITCARDNUMBER": CREDIT_CARD, "DRIVERLICENSENUM": DRIVER_LICENSE, "TAXNUM": TAX_ID, "SOCIALNUM": NATIONAL_ID,
    "IDCARDNUM": NATIONAL_ID, "PASSPORTNUM": PASSPORT,
})
# v2: the OpenPII spellings of the promoted kinds. An OpenPII organization names no relation to the subject, so it is
# never read as the employer.
TYPE_BY_OPENPII_LABEL: Mapping[str, str] = MappingProxyType({
    **TYPE_BY_OPENPII_LABEL_V1, "USERNAME": USERNAME, "URL": URL, "JOBTITLE": OCCUPATION, "ORGANISATION": ORGANIZATION,
    "BANKNAME": ORGANIZATION, "HOSPITALNAME": ORGANIZATION, "POLICYNUM": GENERIC_ID, "ACCOUNTNUM": ACCOUNT_NUMBER,
})
OPENPII_GIVEN_LABELS = frozenset({"GIVENNAME", "MIDDLENAME"})
OPENPII_SURNAME_LABEL = "SURNAME"
MERGED_NAME_LABEL = "GIVENNAME+SURNAME"


def placeholder(type_name: str) -> str:
    return PLACEHOLDER_FORMAT.format(type=type_name)


_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def tokens_of(key: str) -> tuple[str, ...]:
    """Lower-cased word tokens of a key: `Passport No.` -> `("passport", "no")`."""
    return tuple(token for token in _TOKEN_SPLIT_RE.split(key.lower()) if token)


# v2: the kept labels rendered as placeholders. The key classes still say kept, so these values are searched where v1
# searched them (the late literal phase) and never enter `unlocated`; only the rendering changes, which keeps every
# v1 offset and every `possible_leak` flag. A profile states one generic identifier, so professional license numbers
# share it.
PROMOTED_TYPE_BY_KEPT_LABEL: Mapping[str, str] = MappingProxyType({
    KEPT_USERNAME: USERNAME, KEPT_URL: URL, KEPT_OCCUPATION: OCCUPATION, KEPT_ORGANIZATION: ORGANIZATION,
    KEPT_GENERIC_ID: GENERIC_ID, KEPT_LICENSE_NUMBER: GENERIC_ID, KEPT_ACCOUNT_NUMBER: ACCOUNT_NUMBER, KEPT_IBAN: IBAN,
})
# An organization key names the subject's own employer when its stem is one of these words alone or mentions the
# employer (`previous_employer`); a qualified stem (`insurance_company`, `defendant_company`) is another party.
EMPLOYER_STEMS = frozenset({"employer", "company", "business", "workplace", "organization", "organisation"})


def is_employer_key(key: str) -> bool:
    """Whether an organization key names the subject's employer rather than a bank, court or other party."""
    tokens = tokens_of(key)
    stem = tokens[:-1] if len(tokens) > 1 and tokens[-1] == "name" else tokens
    return (len(stem) == 1 and stem[0] in EMPLOYER_STEMS) or "employer" in stem


def promoted_type(kept_label: str, key: str) -> str | None:
    """The placeholder type a kept value is rendered as, or None when it stays verbatim."""
    type_name = PROMOTED_TYPE_BY_KEPT_LABEL.get(kept_label)
    if type_name == ORGANIZATION and is_employer_key(key):
        return EMPLOYER
    return type_name
