"""Placeholder vocabulary and the two label maps: OpenPII labels and tokenized Privasis attribute keys.

Privasis keys are free-form (1.4M distinct profile keys), so `classify_key` works on the key's word
tokens, never on substrings: `hotel_name` must not hit "tel" and `cardiologist_name` must not hit "card".
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

from ..benchmarks.labels import _ORGANIZATION_NAME_STEMS, _PERSON_KEYS, _THING_NAME_STEMS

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

# The 19 types of the v1 build; code reading a v1 dataset should check placeholders against these.
TEMPLATE_TYPES_V1 = (
    EMAIL,
    PHONE,
    FULL_NAME,
    GIVEN_NAME,
    SURNAME,
    ADDRESS,
    ADDRESS_STREET,
    ADDRESS_BUILDINGNUM,
    ADDRESS_CITY,
    ADDRESS_STATE,
    ADDRESS_ZIPCODE,
    ADDRESS_COUNTRY,
    DOB,
    DATE,
    CREDIT_CARD,
    DRIVER_LICENSE,
    TAX_ID,
    NATIONAL_ID,
    PASSPORT,
)
PROMOTED_TYPES = (USERNAME, URL, OCCUPATION, EMPLOYER, ORGANIZATION, GENERIC_ID, ACCOUNT_NUMBER, IBAN)
# Appended, so every v1 type keeps its position.
TEMPLATE_TYPES = (*TEMPLATE_TYPES_V1, *PROMOTED_TYPES)
TEMPLATE_TYPE_SET = frozenset(TEMPLATE_TYPES)
# v1 (2026-09-10) is the 19 types; v2 (2026-10-06) added the promoted types; v3 (2026-10-07) masks every spelling
# of a located number and gives every span a `value_id`, with the same 27 types. v1 and v2 builds stay reproducible
# with `version=TEMPLATE_VERSION_V1` / `TEMPLATE_VERSION_V2`.
TEMPLATE_VERSION_V1 = 1
TEMPLATE_VERSION_V2 = 2
TEMPLATE_VERSION_V3 = 3
TEMPLATE_VERSION = TEMPLATE_VERSION_V3
NAME_TYPES = (FULL_NAME, GIVEN_NAME, SURNAME)
NAME_TYPE_SET = frozenset(NAME_TYPES)
ADDRESS_TYPES = (
    ADDRESS,
    ADDRESS_STREET,
    ADDRESS_BUILDINGNUM,
    ADDRESS_CITY,
    ADDRESS_STATE,
    ADDRESS_ZIPCODE,
    ADDRESS_COUNTRY,
)
PLACEHOLDER_FORMAT = "<{type}>"
PLACEHOLDER_RE = re.compile(r"<([A-Z_]+)>")

# One value string claimed under keys of different types keeps the earliest type here.
TYPE_PRECEDENCE = (
    EMAIL,
    PHONE,
    CREDIT_CARD,
    PASSPORT,
    DRIVER_LICENSE,
    TAX_ID,
    NATIONAL_ID,
    DOB,
    DATE,
    ADDRESS,
    ADDRESS_STREET,
    ADDRESS_BUILDINGNUM,
    ADDRESS_ZIPCODE,
    ADDRESS_CITY,
    ADDRESS_STATE,
    ADDRESS_COUNTRY,
    FULL_NAME,
    GIVEN_NAME,
    SURNAME,
)
RANK_BY_TYPE = MappingProxyType({type_name: rank for rank, type_name in enumerate(TYPE_PRECEDENCE)})
KEPT_RANK = len(TYPE_PRECEDENCE)

# Out-of-list kinds that are located like v1 kept values; those in `PROMOTED_TYPE_BY_KEPT_LABEL` are rendered as
# placeholders since v2, the rest stay verbatim (`kept_pii`).
KEPT_AGE = "AGE"
KEPT_SEX = "SEX"
KEPT_USERNAME = "USERNAME"
KEPT_URL = "URL"
KEPT_NATIONALITY = "NATIONALITY"
KEPT_OCCUPATION = "OCCUPATION"
KEPT_ORGANIZATION = "ORGANIZATION"
KEPT_BLOOD_TYPE = "BLOOD_TYPE"
KEPT_ETHNICITY = "ETHNICITY"
KEPT_RELIGION = "RELIGION"
KEPT_MARITAL_STATUS = "MARITAL_STATUS"
KEPT_MEDICAL_CONDITION = "MEDICAL_CONDITION"
KEPT_IP_ADDRESS = "IP_ADDRESS"
KEPT_LICENSE_NUMBER = "LICENSE_NUMBER"
KEPT_GENERIC_ID = "GENERIC_ID"
# Bank identifiers were kept verbatim in v1 by decision (2026-09-10); v2 (2026-10-06) masks them for the profile IBAN.
KEPT_ACCOUNT_NUMBER = "ACCOUNT_NUMBER"
KEPT_IBAN = "IBAN"
# Kept labels of the span-annotated Gretel and Privy sources (2026-10-10): bank identifiers, card codes, secrets, times
# and titles. None names a person in the scored taxonomy, so all stay verbatim (TITLE / TIME / PASSWORD as OpenPII
# spells them).
KEPT_TITLE = "TITLE"
KEPT_TIME = "TIME"
KEPT_DATE_TIME = "DATE_TIME"
KEPT_PASSWORD = "PASSWORD"
KEPT_PIN = "PIN"
KEPT_API_KEY = "API_KEY"
KEPT_SWIFT_BIC = "SWIFT_BIC"
KEPT_ROUTING_NUMBER = "ROUTING_NUMBER"
KEPT_CVV = "CVV"
KEPT_CARD_EXPIRY = "CARD_EXPIRY"
KEPT_GEO_COORDINATES = "GEO_COORDINATES"
KEPT_LICENSE_PLATE = "LICENSE_PLATE"
KEPT_IMEI = "IMEI"
KEPT_MAC_ADDRESS = "MAC_ADDRESS"

# v3: numbers whose other spellings in the same text are masked too (`+1-415-742-9385` and `4157429385`), so no
# copy of a masked value survives next to its placeholder. Event dates are left out by decision (2026-10-07).
RESPELLED_TYPES = frozenset({PHONE, CREDIT_CARD, NATIONAL_ID, TAX_ID, PASSPORT, DRIVER_LICENSE, DOB})
# The kept labels behind the promoted identifier placeholders; v2 searched them only literally.
RESPELLED_KEPT_LABELS = frozenset({KEPT_GENERIC_ID, KEPT_LICENSE_NUMBER, KEPT_ACCOUNT_NUMBER, KEPT_IBAN})
RESPELLED_PLACEHOLDER_TYPES = RESPELLED_TYPES | {GENERIC_ID, ACCOUNT_NUMBER, IBAN}

# OpenPII labels -> template types; labels absent here are exported verbatim under their own label. v1 maps only
# onto the 19 v1 types.
TYPE_BY_OPENPII_LABEL_V1: Mapping[str, str] = MappingProxyType(
    {
        "GIVENNAME": GIVEN_NAME,
        "MIDDLENAME": GIVEN_NAME,
        "SURNAME": SURNAME,
        "DOCTORNAME": FULL_NAME,
        "PATIENTNAME": FULL_NAME,
        "EMAIL": EMAIL,
        "TELEPHONENUM": PHONE,
        "STREET": ADDRESS_STREET,
        "BUILDINGNUM": ADDRESS_BUILDINGNUM,
        "CITY": ADDRESS_CITY,
        "STATE": ADDRESS_STATE,
        "ZIPCODE": ADDRESS_ZIPCODE,
        "COUNTRY": ADDRESS_COUNTRY,
        "SECADDRESS": ADDRESS,
        "DATE": DATE,
        "DATEOFBIRTH": DOB,
        "BOD": DOB,
        "CREDITCARDNUMBER": CREDIT_CARD,
        "DRIVERLICENSENUM": DRIVER_LICENSE,
        "TAXNUM": TAX_ID,
        "SOCIALNUM": NATIONAL_ID,
        "IDCARDNUM": NATIONAL_ID,
        "PASSPORTNUM": PASSPORT,
    }
)
TYPE_BY_OPENPII_LABEL: Mapping[str, str] = MappingProxyType(
    {
        **TYPE_BY_OPENPII_LABEL_V1,
        # v2: the OpenPII spellings of the promoted kinds. An OpenPII organization names no relation to the
        # subject, so it is never read as the employer.
        "USERNAME": USERNAME,
        "URL": URL,
        "JOBTITLE": OCCUPATION,
        "ORGANISATION": ORGANIZATION,
        "BANKNAME": ORGANIZATION,
        "HOSPITALNAME": ORGANIZATION,
        "POLICYNUM": GENERIC_ID,
        "ACCOUNTNUM": ACCOUNT_NUMBER,
    }
)
OPENPII_GIVEN_LABELS = frozenset({"GIVENNAME", "MIDDLENAME"})
OPENPII_SURNAME_LABEL = "SURNAME"
OPENPII_NAME_PART_LABELS = OPENPII_GIVEN_LABELS | {OPENPII_SURNAME_LABEL}
MERGED_NAME_LABEL = "GIVENNAME+SURNAME"


def placeholder(type_name: str) -> str:
    """The in-text stand-in for one masked type."""
    return PLACEHOLDER_FORMAT.format(type=type_name)


@dataclass(frozen=True)
class KeyClass:
    """What a Privasis attribute key contributes: a masked template type or a kept label.

    `dob_by_context` marks the bare `date` key, whose hits are DOB only when a born/DOB cue precedes them.
    """

    type: str | None = None
    kept_label: str | None = None
    dob_by_context: bool = False
    # A `*_name` key with an unknown stem: its value must look like a person name to be searched.
    loose: bool = False

    @property
    def masked(self) -> bool:
        return self.type is not None

    @property
    def rank(self) -> int:
        return RANK_BY_TYPE[self.type] if self.type is not None else KEPT_RANK


def _masked(type_name: str) -> KeyClass:
    return KeyClass(type=type_name)


def _kept(label: str) -> KeyClass:
    return KeyClass(kept_label=label)


_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def tokens_of(key: str) -> tuple[str, ...]:
    """Lower-cased word tokens of a key: `Passport No.` -> `("passport", "no")`."""
    return tuple(token for token in _TOKEN_SPLIT_RE.split(key.lower()) if token)


# v2: the kept labels rendered as placeholders. The key classes still say kept, so these values are searched where v1
# searched them (the late literal phase) and never enter `unlocated`; only the rendering changes, which keeps every
# v1 offset and every `possible_leak` flag.
PROMOTED_TYPE_BY_KEPT_LABEL: Mapping[str, str] = MappingProxyType(
    {
        KEPT_USERNAME: USERNAME,
        KEPT_URL: URL,
        KEPT_OCCUPATION: OCCUPATION,
        KEPT_ORGANIZATION: ORGANIZATION,
        KEPT_GENERIC_ID: GENERIC_ID,
        # A profile states one generic identifier, so professional license numbers share it.
        KEPT_LICENSE_NUMBER: GENERIC_ID,
        KEPT_ACCOUNT_NUMBER: ACCOUNT_NUMBER,
        KEPT_IBAN: IBAN,
    }
)
# An organization key names the subject's own employer when its stem is one of these words alone or mentions the
# employer (`previous_employer`); a qualified stem (`insurance_company`, `defendant_company`) is another party.
EMPLOYER_STEMS = frozenset({"employer", "company", "business", "workplace", "organization", "organisation"})
EMPLOYER_TOKEN = "employer"


def is_employer_key(key: str) -> bool:
    """Whether an organization key names the subject's employer rather than a bank, court or other party."""
    tokens = tokens_of(key)
    stem = tokens[:-1] if len(tokens) > 1 and tokens[-1] == "name" else tokens
    return (len(stem) == 1 and stem[0] in EMPLOYER_STEMS) or EMPLOYER_TOKEN in stem


def promoted_type(kept_label: str, key: str) -> str | None:
    """The placeholder type a kept value is rendered as, or None when it stays verbatim."""
    type_name = PROMOTED_TYPE_BY_KEPT_LABEL.get(kept_label)
    if type_name == ORGANIZATION and is_employer_key(key):
        return EMPLOYER
    return type_name


def _table(class_by_keys: Mapping[str, KeyClass]) -> dict[tuple[str, ...], KeyClass]:
    return {tokens_of(key): key_class for key, key_class in class_by_keys.items()}


def _keys(spelled: str, key_class: KeyClass) -> dict[str, KeyClass]:
    return {key: key_class for key in spelled.split()}


EXACT_CLASS_BY_TOKENS: Mapping[tuple[str, ...], KeyClass] = MappingProxyType(
    _table(
        {
            **_keys("full_name name person_name full_legal_name legal_name", _masked(FULL_NAME)),
            # Signature fields hold hashes and job titles as often as names: the value decides.
            **_keys("signature signature_name prepared_by signed_by", KeyClass(type=FULL_NAME, loose=True)),
            **_keys("first_name given_name forename middle_name", _masked(GIVEN_NAME)),
            **_keys("last_name surname family_name", _masked(SURNAME)),
            **_keys("email email_address e_mail", _masked(EMAIL)),
            **_keys("phone phone_number telephone mobile mobile_number mobile_phone phone_mobile fax "
                    "contact_number cell cellphone whatsapp", _masked(PHONE)),
            **_keys("address residential_address home_address mailing_address current_address postal_address "
                    "residence current_residence primary_residence registered_address addresses", _masked(ADDRESS)),
            **_keys("street street_name street_address", _masked(ADDRESS_STREET)),
            **_keys("house_number building_number", _masked(ADDRESS_BUILDINGNUM)),
            **_keys("city town municipality hometown current_city city_of_residence residence_city",
                    _masked(ADDRESS_CITY)),
            **_keys("state province county", _masked(ADDRESS_STATE)),
            **_keys("postal_code postcode zip zip_code zipcode pin_code pincode", _masked(ADDRESS_ZIPCODE)),
            **_keys("country residence_country country_of_residence home_country", _masked(ADDRESS_COUNTRY)),
            **_keys("passport passport_number passport_no passport_num internal_passport_number",
                    _masked(PASSPORT)),
            **_keys("ssn social_security_number national_insurance_number national_id national_id_number "
                    "national_id_card_number national_identity_card_number national_identity_number "
                    "national_identification_number identity_card_number identification_number "
                    "identity_document_number resident_registration_number resident_identity_card_number "
                    "national_registration_card_number personal_identity_number aadhaar aadhaar_number "
                    "aadhaar_card_number aadhaar_no aadhar_number personnummer cpr_number bsn curp ktp_number "
                    "pesel nric cnic my_number emirates_id personalausweis_number thai_national_id "
                    "south_african_id_number rg_number voter_id dni cedula cedula_number rut cuil nik mykad ic_number sin nino hkid "
                    "tc_kimlik kimlik_no cnp jmbg oib egn amka nin bvn ghana_card_number national_insurance_no",
                    _masked(NATIONAL_ID)),
            **_keys("tax_id tax_identification_number taxpayer_id tin pan cpf nif nie vat_number ein afm codice_fiscale "
                    "steuer_id utr itin abn", _masked(TAX_ID)),
            **_keys("driver_license driver_license_number drivers_license_number driving_licence_number "
                    "driving_license_number drivers_licence_number", _masked(DRIVER_LICENSE)),
            **_keys("account_number bank_account_number bank_account account_no", _kept(KEPT_ACCOUNT_NUMBER)),
            **_keys("iban bank_iban", _kept(KEPT_IBAN)),
            **_keys("credit_card_number card_number debit_card_number", _masked(CREDIT_CARD)),
            **_keys("date_of_birth dob birth_date birthdate birthday", _masked(DOB)),
            "date": KeyClass(type=DATE, dob_by_context=True),
            "age": _kept(KEPT_AGE),
            **_keys("sex gender", _kept(KEPT_SEX)),
            **_keys("user_handle username user_name handle nickname screen_name display_name",
                    _kept(KEPT_USERNAME)),
            **_keys("url website personal_website linkedin linkedin_profile linkedin_url homepage",
                    _kept(KEPT_URL)),
            **_keys("nationality citizenship", _kept(KEPT_NATIONALITY)),
            **_keys("occupation position job_title role profession", _kept(KEPT_OCCUPATION)),
            **_keys("employer company organization organisation", _kept(KEPT_ORGANIZATION)),
            "blood_type": _kept(KEPT_BLOOD_TYPE),
            "ethnicity": _kept(KEPT_ETHNICITY),
            "religion": _kept(KEPT_RELIGION),
            "marital_status": _kept(KEPT_MARITAL_STATUS),
            **_keys("medical_condition diagnosis", _kept(KEPT_MEDICAL_CONDITION)),
            "ip_address": _kept(KEPT_IP_ADDRESS),
            **_keys("employee_id case_number policy_number reference_number patient_id customer_id member_id "
                    "student_id", _kept(KEPT_GENERIC_ID)),
        }
    )
)
ID_NUMBER_TOKENS = ("id", "number")

# Compound keys ending in one of these describe a value, not a value itself.
DENY_LAST_TOKENS = frozenset(
    "type status year subject model issuer authority last4 ending balance limit amount form plate "
    "method category format period duration class level score size fee count place issue checksum provider "
    "brand version reason purpose description notes note comment comments summary details content body "
    "message text topic theme goal goals objective history preference preferences".split()
)
# `*_state` / `*_country` are address parts only after one of these; `passport_country` is not.
PLACE_QUALIFIERS = frozenset("residence residential home address location current mailing permanent".split())
DOB_SUFFIXES = (("date", "of", "birth"), ("dob",), ("birth", "date"), ("birthdate",), ("birthday",))
DATE_LAST_TOKENS = frozenset("date dates datetime expiry expires expiration deadline".split())
DATE_ONLY_WITH_DATE_TOKEN = frozenset({"issued"})
DATE_SUFFIXES = (("valid", "until"), ("valid", "till"), ("date", "time"))
PHONE_LAST_TOKENS = frozenset("phone mobile fax telephone cellphone whatsapp".split())
PHONE_SUFFIXES = (
    ("phone", "number"), ("contact", "number"), ("mobile", "number"), ("phone", "no"),
    ("telephone", "number"), ("fax", "number"), ("cell", "number"),
)
NON_POSTAL_ADDRESS_PREFIXES = frozenset("email e mail ip mac wallet web url bitcoin crypto server memory".split())
ZIPCODE_SUFFIXES = (("postal", "code"), ("zip", "code"), ("zip",), ("postcode",), ("pin", "code"), ("pincode",))
STREET_SUFFIXES = (("street",), ("street", "address"), ("street", "name"))
PASSPORT_SUFFIXES = (("passport", "number"), ("passport", "no"), ("passport",))
LICENSE_SUFFIXES = (("license", "number"), ("licence", "number"), ("license", "no"), ("licence", "no"))
DRIVER_TOKENS = frozenset("driver drivers driving dl".split())
ID_SUFFIXES = (
    ("id", "number"), ("id", "card", "number"), ("identity", "card", "number"), ("id", "no"),
    ("identity", "number"), ("identification", "number"),
)
NATIONAL_TOKENS = frozenset("national identity resident citizen citizenship aadhaar aadhar government state".split())
ACCOUNT_SUFFIXES = (("account", "number"), ("account", "no"), ("bank", "account"))
IBAN_SUFFIXES = (("iban",),)
CARD_SUFFIXES = (("card", "number"), ("card", "no"))
CREDIT_TOKENS = frozenset("credit debit payment visa mastercard amex".split())
TAX_TOKENS = frozenset("tax pan".split())
SSN_SUFFIXES = (("ssn",), ("social", "security", "number"))
TAX_SUFFIXES = (("tax", "id"), ("tax", "number"), ("taxpayer", "id"), ("tin",), ("vat", "number"),
                ("tax", "identification", "number"))
GIVEN_NAME_SUFFIXES = (("first", "name"), ("given", "name"), ("middle", "name"), ("forename",))
SURNAME_SUFFIXES = (("last", "name"), ("family", "name"), ("maiden", "name"), ("surname",))
FULL_NAME_SUFFIXES = (("full", "name"), ("legal", "name"))
USERNAME_SUFFIXES = (("user", "name"), ("screen", "name"), ("display", "name"), ("nick", "name"), ("handle",),
                     ("username",))
URL_LAST_TOKENS = frozenset("url website linkedin homepage".split())
NATIONALITY_LAST_TOKENS = frozenset("nationality citizenship".split())
ROLE_NOUNS = frozenset(
    "therapist doctor physician attorney judge notary mentor supervisor counselor counsellor client applicant "
    "patient employee witness recipient sender author children witnesses participants dependents attendees "
    "guests signatories referee referees holder policyholder cardholder accountholder".split()
)
PERSON_KEYS = frozenset(_PERSON_KEYS) | ROLE_NOUNS
# Stems whose `*_name` is a thing, beyond the benchmark table: channels, works, code and the like.
EXTRA_THING_STEMS = frozenset(
    "channel blog podcast page song album book movie film show series character item menu wine car plant "
    "flower tree font theme variable function branch repo repository package library module script template "
    "folder directory contract agreement treatment procedure surgery therapy test exam lesson activity hobby "
    "sport exercise technique style genre language dialect currency token coin stock fund bond ticker disease "
    "condition symptom vaccine allergy allergen ingredient spice herb fabric material machine equipment "
    "instrument holiday season month day week era unit initiative service strategy framework methodology "
    "protocol standard certificate certification license licence degree diploma qualification skill".split()
)
# Keys relating two things (`last_words_of_son`, `stays_with_son`) describe a relation, not a person.
RELATION_TOKENS = frozenset("of with per for by from to in on at about".split())
ORGANIZATION_STEMS = tuple(_ORGANIZATION_NAME_STEMS)
THING_STEMS = tuple(_THING_NAME_STEMS) + tuple(sorted(EXTRA_THING_STEMS))


def _ends_with_any(tokens: Sequence[str], suffixes: Sequence[tuple[str, ...]]) -> bool:
    return any(len(tokens) >= len(suffix) and tuple(tokens[-len(suffix):]) == suffix for suffix in suffixes)


def _stem_matches(stem: Sequence[str], stems: Sequence[str]) -> bool:
    joined = "_".join(stem)
    return any(joined == word or joined.endswith("_" + word) for word in stems)


def id_type_family(id_type: str) -> str:
    """The template type behind Privasis `id_number`, decided by the row's free-text `id_type`."""
    tokens = tokens_of(id_type)
    if any(token.startswith("driv") for token in tokens):
        return DRIVER_LICENSE
    if "passport" in tokens:
        return PASSPORT
    if any(token in ("cpf", "pan", "tin", "tax", "nif", "cuit", "taxpayer") for token in tokens):
        return TAX_ID
    return NATIONAL_ID


def _classify_name_key(tokens: tuple[str, ...]) -> KeyClass | None:
    if RELATION_TOKENS & set(tokens):
        return None
    if _ends_with_any(tokens, USERNAME_SUFFIXES):
        return _kept(KEPT_USERNAME)
    if _ends_with_any(tokens, GIVEN_NAME_SUFFIXES):
        return _masked(GIVEN_NAME)
    if _ends_with_any(tokens, SURNAME_SUFFIXES):
        return _masked(SURNAME)
    if _ends_with_any(tokens, FULL_NAME_SUFFIXES):
        return _masked(FULL_NAME)
    if tokens[-1] == "name":
        stem = tokens[:-1]
        if _stem_matches(stem, ORGANIZATION_STEMS):
            return _kept(KEPT_ORGANIZATION)
        if _stem_matches(stem, THING_STEMS):
            return None
        if _stem_matches(stem, tuple(PERSON_KEYS)):
            return _masked(FULL_NAME)
        return KeyClass(type=FULL_NAME, loose=True)
    if "_".join(tokens) in PERSON_KEYS or (len(tokens) == 2 and tokens[-1] in PERSON_KEYS):
        return _masked(FULL_NAME)
    return None


@lru_cache(maxsize=500_000)
def classify_key(key: str, *, id_type: str = "") -> KeyClass | None:
    """Map one attribute key onto a masked type or a kept label; None means the key is never searched."""
    tokens = tokens_of(key)
    if not tokens:
        return None
    exact = EXACT_CLASS_BY_TOKENS.get(tokens)
    if exact is not None:
        return exact
    if tokens == ID_NUMBER_TOKENS:
        return _masked(id_type_family(id_type))
    last = tokens[-1]
    if last in DENY_LAST_TOKENS or tokens[0] == "number":
        return None
    if last in ("state", "country") and tokens[-2] not in PLACE_QUALIFIERS:
        return None
    if _ends_with_any(tokens, DOB_SUFFIXES):
        return _masked(DOB)
    if last in DATE_LAST_TOKENS or tokens[:2] == ("date", "of") or _ends_with_any(tokens, DATE_SUFFIXES):
        return _masked(DATE)
    if last in DATE_ONLY_WITH_DATE_TOKEN and "date" in tokens:
        return _masked(DATE)
    if last == "email" or tokens[-2:] == ("email", "address") or tokens[-2:] == ("e", "mail"):
        return _masked(EMAIL)
    if last in PHONE_LAST_TOKENS or _ends_with_any(tokens, PHONE_SUFFIXES):
        return _masked(PHONE)
    if last == "address":
        return None if tokens[-2] in NON_POSTAL_ADDRESS_PREFIXES else _masked(ADDRESS)
    if last == "city":
        return _masked(ADDRESS_CITY)
    if last == "state":
        return _masked(ADDRESS_STATE)
    if last == "country":
        return _masked(ADDRESS_COUNTRY)
    if _ends_with_any(tokens, ZIPCODE_SUFFIXES):
        return _masked(ADDRESS_ZIPCODE)
    if _ends_with_any(tokens, STREET_SUFFIXES):
        return _masked(ADDRESS_STREET)
    if _ends_with_any(tokens, PASSPORT_SUFFIXES):
        return _masked(PASSPORT)
    if _ends_with_any(tokens, LICENSE_SUFFIXES):
        return _masked(DRIVER_LICENSE) if DRIVER_TOKENS & set(tokens) else _kept(KEPT_LICENSE_NUMBER)
    if last in ("license", "licence"):
        return _masked(DRIVER_LICENSE) if DRIVER_TOKENS & set(tokens) else None
    if _ends_with_any(tokens, SSN_SUFFIXES):
        return _masked(NATIONAL_ID)
    if _ends_with_any(tokens, TAX_SUFFIXES):
        return _masked(TAX_ID)
    if _ends_with_any(tokens, ACCOUNT_SUFFIXES):
        return _kept(KEPT_ACCOUNT_NUMBER)
    if _ends_with_any(tokens, IBAN_SUFFIXES):
        return _kept(KEPT_IBAN)
    if _ends_with_any(tokens, CARD_SUFFIXES):
        if CREDIT_TOKENS & set(tokens):
            return _masked(CREDIT_CARD)
        if TAX_TOKENS & set(tokens):
            return _masked(TAX_ID)
        return _masked(NATIONAL_ID) if (NATIONAL_TOKENS | {"registration"}) & set(tokens) else None
    if _ends_with_any(tokens, ID_SUFFIXES):
        return _masked(NATIONAL_ID) if NATIONAL_TOKENS & set(tokens) else None
    if last in URL_LAST_TOKENS:
        return _kept(KEPT_URL)
    if last in NATIONALITY_LAST_TOKENS:
        return _kept(KEPT_NATIONALITY)
    if tokens[-2:] == ("job", "title"):
        return _kept(KEPT_OCCUPATION)
    if last == "id" and len(tokens) > 1:
        return _kept(KEPT_GENERIC_ID)
    return _classify_name_key(tokens)
