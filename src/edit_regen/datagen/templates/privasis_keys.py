"""Privasis attribute keys -> template types or kept labels.

Privasis keys are free-form (1.4M distinct profile keys), so `classify_key` works on the key's word tokens
(`types.tokens_of`), never on substrings: `hotel_name` must not hit "tel" and `cardiologist_name` must not hit "card".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

from ..benchmarks import labels as benchmark_labels
from .types import (
    ADDRESS,
    ADDRESS_BUILDINGNUM,
    ADDRESS_CITY,
    ADDRESS_COUNTRY,
    ADDRESS_STATE,
    ADDRESS_STREET,
    ADDRESS_ZIPCODE,
    CREDIT_CARD,
    DATE,
    DOB,
    DRIVER_LICENSE,
    EMAIL,
    FULL_NAME,
    GIVEN_NAME,
    KEPT_ACCOUNT_NUMBER,
    KEPT_AGE,
    KEPT_BLOOD_TYPE,
    KEPT_ETHNICITY,
    KEPT_GENERIC_ID,
    KEPT_IBAN,
    KEPT_IP_ADDRESS,
    KEPT_LICENSE_NUMBER,
    KEPT_MARITAL_STATUS,
    KEPT_MEDICAL_CONDITION,
    KEPT_NATIONALITY,
    KEPT_OCCUPATION,
    KEPT_ORGANIZATION,
    KEPT_RANK,
    KEPT_RELIGION,
    KEPT_SEX,
    KEPT_URL,
    KEPT_USERNAME,
    NATIONAL_ID,
    PASSPORT,
    PHONE,
    RANK_BY_TYPE,
    SURNAME,
    TAX_ID,
    tokens_of,
)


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
PERSON_KEYS = benchmark_labels.PERSON_KEYS | ROLE_NOUNS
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
ORGANIZATION_STEMS = tuple(benchmark_labels.ORGANIZATION_NAME_STEMS)
THING_STEMS = tuple(benchmark_labels.THING_NAME_STEMS) + tuple(sorted(EXTRA_THING_STEMS))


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
