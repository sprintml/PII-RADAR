"""Fold each benchmark's own label vocabulary onto one evaluation vocabulary.

The eval label is the `Kind` name wherever the quality taxonomy maps the source label to a real kind
(`PERSON_NAME`, `EMAIL`, `PHONE`, `DOB`, ...). Labels the taxonomy calls UNCHECKABLE or does not know
keep their own name uppercased on the closed-vocabulary datasets (Nemotron, ai4privacy). Privasis-Zero
attribute keys are free text, so unknown keys first go through a conservative suffix map
(`*_email`, `*_phone`, `*_address`, `*_name`, ...) and otherwise collapse to one bucket per record
section (`OTHER_PROFILE` / `OTHER_EVENT`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

from ..pii_quality.taxonomy import Kind, kind_for

PRIVASIS_TAXONOMY_KEY = "privasis_zero"
# FiNER-139's 139 XBRL tags are financial facts, not PII; they collapse to one bucket so the
# per-type tables stay readable, and each span's `source_label` keeps the full tag.
FINER_TAXONOMY_KEY = "finer"
FINANCIAL_FACT_LABEL = "FINANCIAL_FACT"
OTHER_PREFIX = "OTHER"
PROFILE_SECTION = "profile"
EVENT_SECTION = "event"
_NON_LABEL_CHARS = re.compile(r"[^A-Z0-9]+")

# Ordered: the first matching suffix wins, so `_email_address` is EMAIL before `_address` is ADDRESS.
PRIVASIS_KIND_BY_KEY_SUFFIX = MappingProxyType(
    {
        "_email_address": Kind.EMAIL,
        "_email": Kind.EMAIL,
        "_phone_number": Kind.PHONE,
        "_phone": Kind.PHONE,
        "_fax": Kind.PHONE,
        "_mobile": Kind.PHONE,
        "_address": Kind.ADDRESS,
        "_ssn": Kind.SSN,
        "_passport_number": Kind.PASSPORT,
        "_license_number": Kind.DRIVER_LICENSE,
        "_id_number": Kind.NATIONAL_ID,
        "_date_of_birth": Kind.DOB,
        "_dob": Kind.DOB,
        "_birth_date": Kind.DOB,
        "_date": Kind.DATE,
        "_url": Kind.URL,
        "_website": Kind.URL,
        "_username": Kind.USERNAME,
        "_handle": Kind.USERNAME,
        "_iban": Kind.IBAN,
        "_account_number": Kind.ACCOUNT_NUMBER,
        "_zip_code": Kind.ZIPCODE,
        "_postal_code": Kind.ZIPCODE,
        "_postcode": Kind.ZIPCODE,
        "_age": Kind.AGE,
        "_name": Kind.PERSON_NAME,
    }
)
# A `*_name` key whose stem names an institution or a thing, not a person.
_ORGANIZATION_NAME_STEMS = (
    "company",
    "organization",
    "organisation",
    "employer",
    "hospital",
    "clinic",
    "school",
    "university",
    "college",
    "bank",
    "court",
    "agency",
    "firm",
    "business",
    "institution",
    "department",
    "insurer",
    "insurance",
    "vendor",
    "supplier",
    "provider",
    "platform",
    "team",
    "club",
    "church",
    "ngo",
    "charity",
    "foundation",
    "ministry",
    "authority",
    "station",
    "practice",
    "pharmacy",
    "hotel",
    "airline",
    "shop",
    "store",
    "restaurant",
    "law_firm",
    "publisher",
    "network",
    "brand",
)
_THING_NAME_STEMS = (
    "event",
    "project",
    "product",
    "program",
    "programme",
    "course",
    "drug",
    "medication",
    "medicine",
    "file",
    "document",
    "report",
    "case",
    "policy",
    "plan",
    "scheme",
    "award",
    "prize",
    "campaign",
    "festival",
    "conference",
    "workshop",
    "ceremony",
    "exhibition",
    "tournament",
    "match",
    "game",
    "app",
    "software",
    "system",
    "tool",
    "device",
    "vehicle",
    "ship",
    "boat",
    "vessel",
    "street",
    "road",
    "river",
    "mountain",
    "place",
    "venue",
    "building",
    "route",
    "trail",
    "domain",
    "server",
    "database",
    "dataset",
    "table",
    "model",
    "species",
    "breed",
    "dish",
    "recipe",
    "yarn",
    "color",
    "colour",
    "pet",
    "horse",
    "dog",
    "cat",
    "job",
    "role",
    "position",
    "title",
    "user",
    "account",
    "group",
    "category",
    "type",
    "kind",
    "class",
)


def _uppercase_label(label: str) -> str:
    """`race_ethnicity` -> `RACE_ETHNICITY`, `Credit Card` -> `CREDIT_CARD`."""
    return _NON_LABEL_CHARS.sub("_", label.strip().upper()).strip("_") or OTHER_PREFIX


# Keys that hold a relative's or contact's name without saying `_name`.
_PERSON_KEYS = frozenset(
    {
        "father",
        "mother",
        "spouse",
        "husband",
        "wife",
        "son",
        "daughter",
        "brother",
        "sister",
        "sibling",
        "partner",
        "guardian",
        "parent",
        "child",
        "next_of_kin",
        "emergency_contact",
        "deceased",
        "beneficiary",
        "applicant",
        "petitioner",
        "claimant",
        "patient",
        "employee",
        "tenant",
        "landlord",
        "witness",
        "declarant",
    }
)


def privasis_kind_by_suffix(key: str) -> Kind | None:
    """Kind implied by a free-form Privasis attribute key's suffix, or None when nothing conservative fits."""
    lowered = key.lower()
    if lowered in _PERSON_KEYS or any(
        lowered.endswith("_" + word) for word in _PERSON_KEYS
    ):
        return Kind.PERSON_NAME
    for suffix, kind in PRIVASIS_KIND_BY_KEY_SUFFIX.items():
        if not lowered.endswith(suffix):
            continue
        if kind is Kind.PERSON_NAME:
            stem = lowered[: -len(suffix)]
            if any(
                stem == word or stem.endswith("_" + word)
                for word in _ORGANIZATION_NAME_STEMS
            ):
                return Kind.ORGANIZATION
            if any(
                stem == word or stem.endswith("_" + word) for word in _THING_NAME_STEMS
            ):
                return None
        return kind
    return None


def eval_label(
    taxonomy_key: str, source_label: str, *, section: str | None = None
) -> str:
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
        return f"{OTHER_PREFIX}_{bucket.upper()}"
    return _uppercase_label(source_label)


def is_mapped(taxonomy_key: str, source_label: str) -> bool:
    """Whether the taxonomy knows the label at all; an explicit UNCHECKABLE entry still counts as known."""
    warned: set[str] = set()
    kind_for(taxonomy_key, source_label, warned=warned)
    return not warned


# --- Scrubber mask labels vs. the benchmarks' gold vocabulary -------------------------------------
#
# The detectors are coarser than the benchmarks (presidio has one DATE_TIME, piiranha one DATE_OF_BIRTH,
# every detector one LOCATION), so one mask label is equivalent to several gold labels. The question the
# table answers is "did the scrubber recognise the identifier class", not whether it can tell a DOB from
# a meeting date. The first entry of each tuple is the primary kind a false positive is charged to; for the
# date masks that is DOB, the only date kind of the taxonomy (DATE stays equivalent so a date mask over a
# generic-date gold span is not a wrong type, but DATE itself is outside `COMMON_KINDS`).
GT_KIND_BY_MASK_LABEL: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "PERSON": ("PERSON_NAME",),
        # pplx-pii-masking's `private_person` is "full name, name part, handle" (PII-TRACE table 2).
        "PERSON_OR_HANDLE": ("PERSON_NAME", "USERNAME"),
        "EMAIL_ADDRESS": ("EMAIL",),
        "PHONE_NUMBER": ("PHONE",),
        "IP_ADDRESS": ("IPV4", "IPV6"),
        "CREDIT_CARD": ("CREDIT_CARD",),
        "DATE_TIME": ("DOB", "DATE", "TIME", "CARD_EXPIRY"),
        "DATE_OF_BIRTH": ("DOB", "DATE"),
        "LOCATION": (
            "ADDRESS",
            "CITY",
            "STREET",
            "COUNTRY",
            "ZIPCODE",
            "BUILDING_NUMBER",
        ),
        "ZIP_CODE": ("ZIPCODE",),
        "URL": ("URL",),
        "DOMAIN": ("URL",),
        # pplx-pii-masking's `private_url` is "personal URL or IP address".
        "URL_OR_IP": ("URL", "IPV4", "IPV6"),
        "USERNAME": ("USERNAME",),
        "SSN": ("SSN",),
        "US_SSN": ("SSN",),
        # Piiranha folds IDCARDNUM and TAXNUM into NATIONAL_ID.
        "NATIONAL_ID": ("NATIONAL_ID", "SSN", "TAX_ID"),
        "US_ITIN": ("TAX_ID",),
        "DRIVERS_LICENSE": ("DRIVER_LICENSE",),
        "US_DRIVER_LICENSE": ("DRIVER_LICENSE",),
        "US_PASSPORT": ("PASSPORT",),
        "PERSONAL_ID": (
            "NATIONAL_ID",
            "SSN",
            "TAX_ID",
            "PASSPORT",
            "DRIVER_LICENSE",
            "GENERIC_ID",
        ),
        "ID_NUMBER": (
            "GENERIC_ID",
            "NATIONAL_ID",
            "ACCOUNT_NUMBER",
            "PASSPORT",
            "DRIVER_LICENSE",
            "TAX_ID",
            "SSN",
        ),
        "ACCOUNT_NUMBER": ("ACCOUNT_NUMBER", "IBAN"),
        "US_BANK_NUMBER": ("ACCOUNT_NUMBER",),
        "BANKING_NUMBER": ("ACCOUNT_NUMBER", "IBAN", "CREDIT_CARD"),
        # pplx-pii-masking's `account_number` is "national ID, SSN, IBAN, card, account ids": its only class for
        # a numeric identifier, so the government documents it has nowhere else to file (passport, driving
        # licence, tax number) are equivalent too.
        "ACCOUNT_OR_ID": (
            "ACCOUNT_NUMBER",
            "IBAN",
            "CREDIT_CARD",
            "NATIONAL_ID",
            "SSN",
            "TAX_ID",
            "PASSPORT",
            "DRIVER_LICENSE",
            "GENERIC_ID",
        ),
        "IBAN_CODE": ("IBAN",),
        "AGE": ("AGE",),
        "ORGANIZATION": ("ORGANIZATION",),
        "PASSWORD": ("PASSWORD", "PASS"),
        "CREDENTIAL": ("PASSWORD", "PASS", "API_KEY", "PIN", "HTTP_COOKIE"),
        "SECRET": ("PASSWORD", "PASS", "API_KEY", "PIN", "HTTP_COOKIE"),
        "MEDICAL_LICENSE": ("GENERIC_ID",),
        "MEDICAL_CONDITION": ("BLOOD_TYPE",),
        "NATIONALITY": ("NATIONALITY", "COUNTRY"),
        "NRP": ("NATIONALITY", "RACE_ETHNICITY", "RELIGIOUS_BELIEF", "POLITICAL_VIEW"),
        "RELIGIOUS_AFFILIATION": ("RELIGIOUS_BELIEF",),
        "DEMOGRAPHIC": ("RACE_ETHNICITY", "GENDER", "SEX", "SEXUALITY"),
        "GENDER": ("GENDER", "SEX"),
    }
)
# Scrubadub's catch-all and PII-RADAR's class-free gate (`radar_redact` writes `[MASKED_PII]`): the value is masked,
# but no type is claimed, so none can be confirmed.
UNTYPED_MASK_LABELS = frozenset({"UNKNOWN", "PII"})

# Gold labels the taxonomy calls UNCHECKABLE and the closed-vocabulary benchmarks keep by name
# (Nemotron quasi-identifiers and credentials, ai4privacy's TIME / SEX / TITLE / PASS, REDACT's
# special-category and HR attributes).
PASSTHROUGH_GOLD_LABELS = frozenset(
    {
        "ACCOUNT_STATEMENTS",
        "MARITAL_STATUS",
        "CITIZENSHIP_STATUS",
        "RELIGION",
        "POLITICAL_PARTY",
        "SEX_ORIENTATION",
        "TRADE_UNION_MEMBERSHIP",
        "PEP_STATUS",
        "CRIME",
        "MEDICAL_INFORMATION",
        "ALLERGY_INFORMATION",
        "SICKNESS_DAY_RECORDS",
        "DISCIPLINARY_ACTION",
        "PERFORMANCE_ASSESSMENT",
        "PROFESSIONAL_BACKGROUND",
        "COMPENSATION_AND_SALARY",
        "EMERGENCY_CONTACT_DETAILS",
        "TIME",
        "PASSWORD",
        "PIN",
        "API_KEY",
        "HTTP_COOKIE",
        "GENDER",
        "SEXUALITY",
        "RACE_ETHNICITY",
        "RELIGIOUS_BELIEF",
        "POLITICAL_VIEW",
        "LANGUAGE",
        "BLOOD_TYPE",
        "CVV",
        "EMPLOYMENT_STATUS",
        "EDUCATION_LEVEL",
        "BIOMETRIC_IDENTIFIER",
        "VEHICLE_IDENTIFIER",
        "LICENSE_PLATE",
        "NATIONALITY",
        "SEX",
        "TITLE",
        "PASS",
    }
)
# Gold labels some mask label is equivalent to; a covered span of any other label is untypeable.
TYPEABLE_GOLD_LABELS = frozenset(
    label for labels in GT_KIND_BY_MASK_LABEL.values() for label in labels
)

# The kinds (almost) every scrubber claims, in table order: the intersection of the scrubbers' scopes
# (`scope.claimed_kinds`) once Scrubadub's seven-type default is set aside, plus the government ids the rewriters
# and Piiranha share. Restricting the eval to this set
# (`kind_scope.restrict_results`) compares detection quality without the vocabulary gap; COUNTRY is out because the
# Anonymizer prompt keeps countries, IBAN because the benchmarks rarely annotate it. DOB is the taxonomy's only date
# kind: a generic DATE (`date` / `date_time` gold, meeting dates, timestamps) is not PII on its own, so it is neither
# counted nor folded into DOB -- a DATE gold span is ignored (`IGNORED_GT_TYPE`), whatever a scrubber did to it.
COMMON_KINDS = (
    "PERSON_NAME",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "STREET",
    "CITY",
    "ZIPCODE",
    "BUILDING_NUMBER",
    "DOB",
    "ACCOUNT_NUMBER",
    "CREDIT_CARD",
    "SSN",
    "NATIONAL_ID",
    "PASSPORT",
    "DRIVER_LICENSE",
    "TAX_ID",
)

# The kinds the eval treats as personal identifiers: `COMMON_KINDS` plus the direct identifiers that only some
# scrubbers name (network addresses, usernames, the benchmarks' generic id numbers). Each scrubber is scored on the
# subset it claims (`scope.claimed_kinds`, applied by `kind_scope.restrict_results_to_claimed`), so a kind a
# scrubber never promised leaves its denominator instead of counting as a miss. Not in: quasi-identifiers (AGE,
# SEX / GENDER, COUNTRY, NATIONALITY, OCCUPATION, ...), ORGANIZATION, URL, credentials (PASSWORD, PIN, API_KEY,
# HTTP_COOKIE, PASS), partial card data (CVV, CARD_EXPIRY), generic DATE / TIME and the special categories: none
# of those identifies a person on its own, whoever claims it.
PII_KINDS = (
    *COMMON_KINDS,
    "IPV4",
    "IPV6",
    # "MAC",
    # "USERNAME",
    # "GENERIC_ID",
    # "IBAN",
)

SENSITIVE_KINDS = (
    "SSN",
    "NATIONAL_ID",
    "PASSPORT",
    "DRIVER_LICENSE",
    "TAX_ID",
    "CREDIT_CARD",
    "ACCOUNT_NUMBER",
    "EMAIL",
    "PHONE",
    "DOB",
    "IPV4",
    "IPV6",
)


def is_equivalent(mask_label: str, gold_label: str) -> bool:
    """Whether a mask carrying `mask_label` names the identifier class of a `gold_label` span."""
    return gold_label in GT_KIND_BY_MASK_LABEL.get(mask_label, ())


def primary_kind(mask_label: str) -> str | None:
    """The gold label a mask label's false positives are charged to; None for unknown or untyped labels."""
    kinds = GT_KIND_BY_MASK_LABEL.get(mask_label)
    return kinds[0] if kinds else None
