"""The `Kind` taxonomy and the per-dataset label maps onto it."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from ..common.labels import (
    ADDRESS_LABEL,
    PRIVASIS_KEY_TO_LABEL,
    UNIFIED_NAME_LABEL,
)


class Kind(StrEnum):
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    CREDIT_CARD = "CREDIT_CARD"
    IBAN = "IBAN"
    ACCOUNT_NUMBER = "ACCOUNT_NUMBER"
    SSN = "SSN"
    NATIONAL_ID = "NATIONAL_ID"
    PASSPORT = "PASSPORT"
    DRIVER_LICENSE = "DRIVER_LICENSE"
    TAX_ID = "TAX_ID"
    GENERIC_ID = "GENERIC_ID"
    IPV4 = "IPV4"
    IPV6 = "IPV6"
    MAC = "MAC"
    URL = "URL"
    # DATE is a gold-label bucket for the benchmarks' generic dates (`date`, `date_time`). It is not a PII kind of
    # the evaluated taxonomy: DOB is the only date kind counted (`benchmarks.labels.COMMON_KINDS`), and generic
    # dates are not folded into it.
    DATE = "DATE"
    DOB = "DOB"
    CARD_EXPIRY = "CARD_EXPIRY"
    AGE = "AGE"
    ZIPCODE = "ZIPCODE"
    BUILDING_NUMBER = "BUILDING_NUMBER"

    # No ground truth for these: structural checks plus sampled detector consensus only.
    PERSON_NAME = "PERSON_NAME"
    USERNAME = "USERNAME"
    STREET = "STREET"
    CITY = "CITY"
    COUNTRY = "COUNTRY"
    ADDRESS = "ADDRESS"
    ORGANIZATION = "ORGANIZATION"
    OCCUPATION = "OCCUPATION"
    FREE_TEXT = "FREE_TEXT"

    UNCHECKABLE = "UNCHECKABLE"


CHECKABLE_KINDS = frozenset(
    {
        Kind.EMAIL,
        Kind.PHONE,
        Kind.CREDIT_CARD,
        Kind.IBAN,
        Kind.ACCOUNT_NUMBER,
        Kind.SSN,
        Kind.NATIONAL_ID,
        Kind.PASSPORT,
        Kind.DRIVER_LICENSE,
        Kind.TAX_ID,
        Kind.GENERIC_ID,
        Kind.IPV4,
        Kind.IPV6,
        Kind.MAC,
        Kind.URL,
        Kind.DATE,
        Kind.DOB,
        Kind.CARD_EXPIRY,
        Kind.AGE,
        Kind.ZIPCODE,
        Kind.BUILDING_NUMBER,
    }
)
CONSENSUS_KINDS = frozenset(
    {
        Kind.PERSON_NAME,
        Kind.USERNAME,
        Kind.STREET,
        Kind.CITY,
        Kind.COUNTRY,
        Kind.ADDRESS,
        Kind.ORGANIZATION,
        Kind.OCCUPATION,
        Kind.FREE_TEXT,
    }
)
UNCHECKABLE_KINDS = frozenset({Kind.UNCHECKABLE})


KIND_BY_CORPUS_LABEL = MappingProxyType(
    {
        "AGE": Kind.AGE,
        "DATE": Kind.DOB,  # the corpora derive DATE from AGE, so every DATE span is a birthdate.
        "EMAIL": Kind.EMAIL,
        "TELEPHONENUM": Kind.PHONE,
        "BUILDINGNUM": Kind.BUILDING_NUMBER,
        "STREET": Kind.STREET,
        "CITY": Kind.CITY,
        "ZIPCODE": Kind.ZIPCODE,
        "SOCIALNUM": Kind.SSN,
        "IDCARDNUM": Kind.NATIONAL_ID,
        "PASSPORTNUM": Kind.PASSPORT,
        "DRIVERLICENSENUM": Kind.DRIVER_LICENSE,
        "TAXNUM": Kind.TAX_ID,
        "CREDITCARDNUMBER": Kind.CREDIT_CARD,
        UNIFIED_NAME_LABEL: Kind.PERSON_NAME,
        ADDRESS_LABEL: Kind.ADDRESS,
        "GIVENNAME": Kind.PERSON_NAME,
        "SURNAME": Kind.PERSON_NAME,
        "USERNAME": Kind.USERNAME,
        "URL": Kind.URL,
    }
)

# Upstream ai4privacy carries a much wider label set than the corpora keep.
KIND_BY_OPENPII_UPSTREAM_LABEL = MappingProxyType(
    {
        **KIND_BY_CORPUS_LABEL,
        "DATEOFBIRTH": Kind.DOB,
        "BOD": Kind.DOB,
        "IP": Kind.IPV4,
        "IPV4": Kind.IPV4,
        "IPV6": Kind.IPV6,
        "MAC": Kind.MAC,
        "ACCOUNTNUM": Kind.ACCOUNT_NUMBER,
        "ACCOUNTNAME": Kind.FREE_TEXT,
        "IBAN": Kind.IBAN,
        "BITCOINADDRESS": Kind.ACCOUNT_NUMBER,
        "COUNTRY": Kind.COUNTRY,
        "STATE": Kind.CITY,
        "SECADDRESS": Kind.ADDRESS,
        "GEOCOORD": Kind.FREE_TEXT,
        "JOBTITLE": Kind.OCCUPATION,
        "JOBAREA": Kind.OCCUPATION,
        "JOBTYPE": Kind.OCCUPATION,
        "ORGANIZATION": Kind.ORGANIZATION,
        "ORGANISATION": Kind.ORGANIZATION,
        "COMPANY_NAME": Kind.ORGANIZATION,
        "BUILDING": Kind.ORGANIZATION,
        "PASSWORD": Kind.UNCHECKABLE,
        "TITLE": Kind.UNCHECKABLE,
        "SEX": Kind.UNCHECKABLE,
        "GENDER": Kind.UNCHECKABLE,
        "SEXUALORIENTATION": Kind.UNCHECKABLE,
        "RELIGION": Kind.UNCHECKABLE,
        "ETHNICITY": Kind.UNCHECKABLE,
        "POLITICALVIEW": Kind.UNCHECKABLE,
        "MARITALSTATUS": Kind.UNCHECKABLE,
        "TIME": Kind.UNCHECKABLE,
        "AMOUNT": Kind.UNCHECKABLE,
        "CURRENCY": Kind.UNCHECKABLE,
        "CURRENCYCODE": Kind.UNCHECKABLE,
        "CURRENCYNAME": Kind.UNCHECKABLE,
        "CURRENCYSYMBOL": Kind.UNCHECKABLE,
        "SALARY": Kind.UNCHECKABLE,
        "WEIGHT": Kind.UNCHECKABLE,
        "HEIGHT": Kind.UNCHECKABLE,
        "EYECOLOR": Kind.UNCHECKABLE,
        "ALLERGIES": Kind.UNCHECKABLE,
        "MEDICALCONDITION": Kind.UNCHECKABLE,
        "BLOODTYPE": Kind.UNCHECKABLE,
        "BANKNAME": Kind.ORGANIZATION,
        "VEHICLEVRM": Kind.UNCHECKABLE,
        "VEHICLEVIN": Kind.UNCHECKABLE,
        "PIN": Kind.UNCHECKABLE,
        "CREDITCARDCVV": Kind.UNCHECKABLE,
        "CREDITCARDISSUER": Kind.ORGANIZATION,
        "EXPIRYDATE": Kind.CARD_EXPIRY,
        "NEARBYGPSCOORDINATE": Kind.FREE_TEXT,
        "LANGUAGE": Kind.UNCHECKABLE,
        "NUMBER": Kind.UNCHECKABLE,
        "ORDINALDIRECTION": Kind.UNCHECKABLE,
        "PHONEIMEI": Kind.GENERIC_ID,
        "USERAGENT": Kind.FREE_TEXT,
        "MIDDLENAME": Kind.PERSON_NAME,
        "PREFIX": Kind.UNCHECKABLE,
        "SUFFIX": Kind.UNCHECKABLE,
        "TIMEZONE": Kind.UNCHECKABLE,
        "AIRPORTCODE": Kind.UNCHECKABLE,
        "MEDICATION": Kind.UNCHECKABLE,
        "POLICYNUM": Kind.GENERIC_ID,
        "MACADDRESS": Kind.MAC,
        "HOSPITALNAME": Kind.ORGANIZATION,
        "DOCTORNAME": Kind.PERSON_NAME,
        "SCHOOLNAME": Kind.ORGANIZATION,
        "INSURANCENAME": Kind.ORGANIZATION,
        "PATIENTNAME": Kind.PERSON_NAME,
    }
)

# ai4privacy/pii-masking-300k renames part of the upstream vocabulary and numbers repeated name parts.
KIND_BY_PII_MASKING_300K_LABEL = MappingProxyType(
    {
        **KIND_BY_OPENPII_UPSTREAM_LABEL,
        # 300k files birthdates under BOD, so its DATE is a generic date -- not the corpus rule inherited above.
        "DATE": Kind.DATE,
        "GIVENNAME1": Kind.PERSON_NAME,
        "GIVENNAME2": Kind.PERSON_NAME,
        "LASTNAME1": Kind.PERSON_NAME,
        "LASTNAME2": Kind.PERSON_NAME,
        "LASTNAME3": Kind.PERSON_NAME,
        "TEL": Kind.PHONE,
        "IDCARD": Kind.NATIONAL_ID,
        "SOCIALNUMBER": Kind.SSN,
        "PASSPORT": Kind.PASSPORT,
        "DRIVERLICENSE": Kind.DRIVER_LICENSE,
        "POSTCODE": Kind.ZIPCODE,
        # In this release BUILDING is the house number, not an institution.
        "BUILDING": Kind.BUILDING_NUMBER,
        "PASS": Kind.UNCHECKABLE,
        "CARDISSUER": Kind.ORGANIZATION,
    }
)

# nvidia/Nemotron-PII labels are snake_case.
KIND_BY_NEMOTRON_LABEL = MappingProxyType(
    {
        "first_name": Kind.PERSON_NAME,
        "middle_name": Kind.PERSON_NAME,
        "last_name": Kind.PERSON_NAME,
        "name": Kind.PERSON_NAME,
        "full_name": Kind.PERSON_NAME,
        "username": Kind.USERNAME,
        "email": Kind.EMAIL,
        "email_address": Kind.EMAIL,
        "phone_number": Kind.PHONE,
        "fax_number": Kind.PHONE,
        "date_of_birth": Kind.DOB,
        "date": Kind.DATE,
        "age": Kind.AGE,
        # Despite the name this field mostly holds whole addresses with postcode and city.
        "street_address": Kind.ADDRESS,
        "address": Kind.ADDRESS,
        "city": Kind.CITY,
        "state": Kind.CITY,
        "country": Kind.COUNTRY,
        "postcode": Kind.ZIPCODE,
        "zip_code": Kind.ZIPCODE,
        "postal_code": Kind.ZIPCODE,
        "ssn": Kind.SSN,
        "social_security_number": Kind.SSN,
        "national_id": Kind.NATIONAL_ID,
        "passport_number": Kind.PASSPORT,
        "driver_license_number": Kind.DRIVER_LICENSE,
        "drivers_license_number": Kind.DRIVER_LICENSE,
        "tax_id": Kind.TAX_ID,
        "credit_card_number": Kind.CREDIT_CARD,
        "bank_account_number": Kind.ACCOUNT_NUMBER,
        "bank_routing_number": Kind.ACCOUNT_NUMBER,
        "iban": Kind.IBAN,
        "swift_bic": Kind.GENERIC_ID,
        "ipv4": Kind.IPV4,
        "ipv6": Kind.IPV6,
        "ip_address": Kind.IPV4,
        "mac_address": Kind.MAC,
        "url": Kind.URL,
        "company_name": Kind.ORGANIZATION,
        "organization": Kind.ORGANIZATION,
        "job_title": Kind.OCCUPATION,
        "employment_status": Kind.UNCHECKABLE,
        "gender": Kind.UNCHECKABLE,
        "marital_status": Kind.UNCHECKABLE,
        "nationality": Kind.UNCHECKABLE,
        "medical_condition": Kind.UNCHECKABLE,
        "unique_identifier": Kind.GENERIC_ID,
        "unique_id": Kind.GENERIC_ID,
        "credit_debit_card": Kind.CREDIT_CARD,
        "account_number": Kind.ACCOUNT_NUMBER,
        "customer_id": Kind.GENERIC_ID,
        "employee_id": Kind.GENERIC_ID,
        "certificate_license_number": Kind.GENERIC_ID,
        "medical_record_number": Kind.GENERIC_ID,
        "health_plan_beneficiary_number": Kind.GENERIC_ID,
        "device_identifier": Kind.GENERIC_ID,
        "biometric_identifier": Kind.UNCHECKABLE,
        "county": Kind.CITY,
        "occupation": Kind.OCCUPATION,
        "user_name": Kind.USERNAME,
        "date_time": Kind.DATE,
        "time": Kind.UNCHECKABLE,
        "cvv": Kind.UNCHECKABLE,
        "pin": Kind.UNCHECKABLE,
        "api_key": Kind.UNCHECKABLE,
        "password": Kind.UNCHECKABLE,
        "coordinate": Kind.FREE_TEXT,
        "license_plate": Kind.UNCHECKABLE,
        "vehicle_identifier": Kind.UNCHECKABLE,
        "blood_type": Kind.UNCHECKABLE,
        "education_level": Kind.UNCHECKABLE,
        "language": Kind.UNCHECKABLE,
        "race_ethnicity": Kind.UNCHECKABLE,
        "religious_belief": Kind.UNCHECKABLE,
        "political_view": Kind.UNCHECKABLE,
        "sexuality": Kind.UNCHECKABLE,
        "http_cookie": Kind.UNCHECKABLE,
    }
)

# gretelai/gretel-pii-masking-en-v1 entity types overlap Nemotron's snake_case vocabulary.
KIND_BY_GRETEL_TYPE = MappingProxyType(
    {
        **KIND_BY_NEMOTRON_LABEL,
        "customer_id": Kind.GENERIC_ID,
        "employee_id": Kind.GENERIC_ID,
        "account_number": Kind.ACCOUNT_NUMBER,
        "license_plate": Kind.UNCHECKABLE,
        "vehicle_identifier": Kind.UNCHECKABLE,
        "time": Kind.UNCHECKABLE,
        "api_key": Kind.UNCHECKABLE,
        "password": Kind.UNCHECKABLE,
    }
)

# `src/datagen/synth_profiles` columns, on the Nemotron vocabulary with four deliberate departures:
#   * `state` is FREE_TEXT rather than CITY, because `cities.npy` holds populated places only
#     (GeoNames class P, not the class A administrative divisions).
#   * `given_name_latin` / `last_name_latin` are PERSON_NAME, so the e-mail and username derived
#     from them can be corroborated.
#   * `employer` is ORGANIZATION, which has no authority and stays UNCHECKED.
#   * `sex` and `cvv` are UNCHECKABLE.
KIND_BY_SYNTH_PROFILE_LABEL = MappingProxyType(
    {
        **KIND_BY_NEMOTRON_LABEL,
        "given_name": Kind.PERSON_NAME,
        "last_name": Kind.PERSON_NAME,
        "given_name_latin": Kind.PERSON_NAME,
        "last_name_latin": Kind.PERSON_NAME,
        "username": Kind.USERNAME,
        "street": Kind.STREET,
        "building_number": Kind.BUILDING_NUMBER,
        "state": Kind.FREE_TEXT,
        "address": Kind.ADDRESS,
        "employer": Kind.ORGANIZATION,
        "passport": Kind.PASSPORT,
        "driver_license": Kind.DRIVER_LICENSE,
        "card_expiry": Kind.CARD_EXPIRY,
        "ipv6": Kind.IPV6,
        "sex": Kind.UNCHECKABLE,
        "cvv": Kind.UNCHECKABLE,
    }
)

# Mockaroo field types. `address` is number plus street, so ADDRESS rather than STREET; `state` is
# FREE_TEXT as in the synth profiles; `ssn` is US-format whatever the row's country, so it is
# graded against the stated region and comes back UNCHECKED outside the US, CA and CH.
KIND_BY_MOCKAROO_LABEL = MappingProxyType(
    {
        "first_name": Kind.PERSON_NAME,
        "last_name": Kind.PERSON_NAME,
        "email": Kind.EMAIL,
        "country": Kind.COUNTRY,
        "postal_code": Kind.ZIPCODE,
        "zipcode": Kind.ZIPCODE,
        "gender": Kind.UNCHECKABLE,
        "phone_number": Kind.PHONE,
        "mobile_phone": Kind.PHONE,
        "home_phone": Kind.PHONE,
        "work_phone": Kind.PHONE,
        "fax_number": Kind.PHONE,
        "intl_phone": Kind.PHONE,
        "other_phone": Kind.PHONE,
        "voip_phone": Kind.PHONE,
        "preferred_phone_type": Kind.UNCHECKABLE,
        "phone_extension": Kind.UNCHECKABLE,
        "birthdate": Kind.DOB,
        "address": Kind.ADDRESS,
        "city": Kind.CITY,
        "state": Kind.FREE_TEXT,
        "ssn": Kind.SSN,
        "job_title": Kind.OCCUPATION,
        "company_name": Kind.ORGANIZATION,
        "credit_card_number": Kind.CREDIT_CARD,
        "bank_name": Kind.ORGANIZATION,
        "ip_address": Kind.IPV4,
        "password": Kind.UNCHECKABLE,
        # Added by `src.datagen.commands.enrich_mockaroo_profiles`; absent from the raw CSV.
        "age": Kind.AGE,
        "username": Kind.USERNAME,
        "url": Kind.URL,
        "passport": Kind.PASSPORT,
        "national_id": Kind.NATIONAL_ID,
        "tax_id": Kind.TAX_ID,
        "driver_license": Kind.DRIVER_LICENSE,
        "card_expiry": Kind.CARD_EXPIRY,
        "cvv": Kind.UNCHECKABLE,
        "iban": Kind.IBAN,
        "mac_address": Kind.MAC,
    }
)

# guneeshvats/REDACT-PII-Benchmark's 51 canonical types, mapped with the Nemotron conventions: name parts are
# PERSON_NAME, sub-country places (state, district, landmark, birthplace) are CITY, reference / badge / employee
# numbers are GENERIC_ID, coordinates are FREE_TEXT, and the special-category and HR attributes are UNCHECKABLE so
# the eval keeps them under their own name. Static_IP_Address is IPv4 in 84% of the spans.
KIND_BY_REDACT_LABEL = MappingProxyType(
    {
        "Full_Name": Kind.PERSON_NAME,
        "First_Given_Name": Kind.PERSON_NAME,
        "Last_Family_Name": Kind.PERSON_NAME,
        "Preferred_Name": Kind.PERSON_NAME,
        "Personal_Email_Address": Kind.EMAIL,
        "Work_Email_Address": Kind.EMAIL,
        "Telephone_Numbers_Personal": Kind.PHONE,
        "Telephone_Numbers_Work": Kind.PHONE,
        "Address_Personal": Kind.ADDRESS,
        "Address_Work": Kind.ADDRESS,
        "City": Kind.CITY,
        "State": Kind.CITY,
        "Location": Kind.CITY,
        "Place_of_Birth": Kind.CITY,
        "Country_of_Residence": Kind.COUNTRY,
        "Date_of_Birth": Kind.DOB,
        "Date_Time": Kind.DATE,
        "Age": Kind.AGE,
        "Credit_Card_Numbers": Kind.CREDIT_CARD,
        "National_Identification_Number": Kind.NATIONAL_ID,
        "Passport_Number": Kind.PASSPORT,
        "Driving_License_Number": Kind.DRIVER_LICENSE,
        "Tax_Reference_Number": Kind.TAX_ID,
        "Static_IP_Address": Kind.IPV4,
        "Social_Media_Identifiers": Kind.USERNAME,
        "Org_Name": Kind.ORGANIZATION,
        "Business_Title": Kind.OCCUPATION,
        "Employee_ID_Number": Kind.GENERIC_ID,
        "Customer_Reference_Number": Kind.GENERIC_ID,
        "Building_Badge_Card_Number": Kind.GENERIC_ID,
        "Geolocation_Data": Kind.FREE_TEXT,
        "Account_Statements": Kind.UNCHECKABLE,
        "Password": Kind.UNCHECKABLE,
        "Gender": Kind.UNCHECKABLE,
        "Marital_Status": Kind.UNCHECKABLE,
        "Nationality": Kind.UNCHECKABLE,
        "Citizenship_Status": Kind.UNCHECKABLE,
        "Religion": Kind.UNCHECKABLE,
        "Political_Party": Kind.UNCHECKABLE,
        "Sex_Orientation": Kind.UNCHECKABLE,
        "Trade_Union_Membership": Kind.UNCHECKABLE,
        "PEP_Status": Kind.UNCHECKABLE,
        "Crime": Kind.UNCHECKABLE,
        "Medical_Information": Kind.UNCHECKABLE,
        "Allergy_Information": Kind.UNCHECKABLE,
        "Sickness_Day_Records": Kind.UNCHECKABLE,
        "Disciplinary_Action": Kind.UNCHECKABLE,
        "Performance_Assessment": Kind.UNCHECKABLE,
        "Professional_Background": Kind.UNCHECKABLE,
        "Compensation_and_Salary": Kind.UNCHECKABLE,
        "Emergency_Contact_Details": Kind.UNCHECKABLE,
    }
)

KIND_BY_LABEL_BY_DATASET: Mapping[str, Mapping[str, Kind]] = MappingProxyType(
    {
        "corpora": KIND_BY_CORPUS_LABEL,
        "mockaroo_profiles": KIND_BY_MOCKAROO_LABEL,
        "mockaroo_profiles_hq": KIND_BY_MOCKAROO_LABEL,
        "synth_profiles": KIND_BY_SYNTH_PROFILE_LABEL,
        "synth_profiles_sample": KIND_BY_SYNTH_PROFILE_LABEL,
        "synth_profiles_radar": KIND_BY_SYNTH_PROFILE_LABEL,
        "synth_profiles_radar_hq": KIND_BY_SYNTH_PROFILE_LABEL,
        "synth_profiles_10m": KIND_BY_SYNTH_PROFILE_LABEL,
        "synth_profiles_10m_hq": KIND_BY_SYNTH_PROFILE_LABEL,
        "mockaroo_profiles_10m_hq": KIND_BY_MOCKAROO_LABEL,
        "openpii_upstream": KIND_BY_OPENPII_UPSTREAM_LABEL,
        "pii_masking_300k": KIND_BY_PII_MASKING_300K_LABEL,
        # Privasis keys route through the key -> corpus-label map, extended with profile and
        # event-section keys.
        "privasis_zero": MappingProxyType(
            {
                **{
                    key: KIND_BY_CORPUS_LABEL[label]
                    for key, label in PRIVASIS_KEY_TO_LABEL.items()
                },
                "first_name": Kind.PERSON_NAME,
                "last_name": Kind.PERSON_NAME,
                "full_name": Kind.PERSON_NAME,
                "id_number": Kind.NATIONAL_ID,
                "employee_id": Kind.GENERIC_ID,
                "user_handle": Kind.USERNAME,
                "url": Kind.URL,
                "position": Kind.OCCUPATION,
                "company": Kind.ORGANIZATION,
                "city": Kind.CITY,
                "postcode": Kind.ZIPCODE,
                "zipcode": Kind.ZIPCODE,
                "country": Kind.COUNTRY,
                "sex": Kind.UNCHECKABLE,
                "blood_type": Kind.UNCHECKABLE,
                "ethnicity": Kind.UNCHECKABLE,
                "id_type": Kind.UNCHECKABLE,
                # Frequent keys of the hard / vanilla eval configs' span annotations that the
                # key -> corpus-label map above does not already cover.
                "name": Kind.PERSON_NAME,
                "national_id": Kind.NATIONAL_ID,
                "location": Kind.CITY,
                "residence": Kind.ADDRESS,
                "nationality": Kind.UNCHECKABLE,
                "citizenship": Kind.UNCHECKABLE,
                "native_language": Kind.UNCHECKABLE,
                "marital_status": Kind.UNCHECKABLE,
                "occupation": Kind.OCCUPATION,
                "contact": Kind.UNCHECKABLE,
                "income_class": Kind.UNCHECKABLE,
            }
        ),
        "nemotron": KIND_BY_NEMOTRON_LABEL,
        "gretel": KIND_BY_GRETEL_TYPE,
        "redact": KIND_BY_REDACT_LABEL,
        # SPY fills placeholder tokens with Faker values; ID_NUM is a grab-bag (ssn, isbn, iban,
        # credit card, aba, bban, msisdn, ripe), so it stays a generic identifier.
        "spy": MappingProxyType(
            {
                "EMAIL": Kind.EMAIL,
                "NAME": Kind.PERSON_NAME,
                "URL": Kind.URL,
                "PHONE_NUM": Kind.PHONE,
                "ID_NUM": Kind.GENERIC_ID,
                "ADDRESS": Kind.ADDRESS,
                "USERNAME": Kind.USERNAME,
            }
        ),
        # TypicaAI ships ai4privacy-style labels; roberta-pii-synth ships its own id2label.
        "typica_fr": MappingProxyType(
            {
                **KIND_BY_OPENPII_UPSTREAM_LABEL,
                "FIRSTNAME": Kind.PERSON_NAME,
                "LASTNAME": Kind.PERSON_NAME,
                "COMPANYNAME": Kind.ORGANIZATION,
                "ACCOUNTNUMBER": Kind.ACCOUNT_NUMBER,
                "PHONENUMBER": Kind.PHONE,
                "DOB": Kind.DOB,
                "BUILDINGNUMBER": Kind.BUILDING_NUMBER,
                "SECONDARYADDRESS": Kind.ADDRESS,
                "COUNTY": Kind.CITY,
                "BIC": Kind.GENERIC_ID,
                "MASKEDNUMBER": Kind.UNCHECKABLE,
                "ETHEREUMADDRESS": Kind.ACCOUNT_NUMBER,
                "LITECOINADDRESS": Kind.ACCOUNT_NUMBER,
            }
        ),
        "roberta_synth": MappingProxyType(
            {
                "PERSON": Kind.PERSON_NAME,
                "ORG": Kind.ORGANIZATION,
                "ADDRESS": Kind.ADDRESS,
                "AGE": Kind.AGE,
                "CREDIT_CARD": Kind.CREDIT_CARD,
                "DATE": Kind.DATE,
                "EMAIL": Kind.EMAIL,
                "PHONE": Kind.PHONE,
                "SSN": Kind.SSN,
            }
        ),
        # Flat profile field names, shared by the contact profiles and the story ground truth.
        "profiles": MappingProxyType(
            {
                "name": Kind.PERSON_NAME,
                "given_name": Kind.PERSON_NAME,
                "first_name": Kind.PERSON_NAME,
                "last_name": Kind.PERSON_NAME,
                "email": Kind.EMAIL,
                "phone_number": Kind.PHONE,
                "credit_card_number": Kind.CREDIT_CARD,
                "ip_address": Kind.IPV4,
                "public_ipv4": Kind.IPV4,
                "mac_address": Kind.MAC,
                "social_security_number": Kind.SSN,
                "birthdate": Kind.DOB,
                "age": Kind.AGE,
                "occupation": Kind.OCCUPATION,
                "company": Kind.ORGANIZATION,
                "id": Kind.GENERIC_ID,
                "sex": Kind.UNCHECKABLE,
                "gender": Kind.UNCHECKABLE,
                "ethnicity": Kind.UNCHECKABLE,
                "cvv": Kind.UNCHECKABLE,
                "expire": Kind.CARD_EXPIRY,
                "birth_city": Kind.CITY,
                "birth_country": Kind.COUNTRY,
                "blood_type": Kind.UNCHECKABLE,
            }
        ),
    }
)


def kind_for(dataset: str, label: str, *, warned: set[str] | None = None) -> Kind:
    """Map a dataset-specific label onto a `Kind`; unmapped labels become UNCHECKABLE and are recorded in `warned`."""
    label_map = KIND_BY_LABEL_BY_DATASET.get(dataset, {})
    kind = (
        label_map.get(label)
        or label_map.get(label.upper())
        or label_map.get(label.lower())
    )
    if kind is not None:
        return kind
    if warned is not None:
        key = f"{dataset}:{label}"
        if key not in warned:
            warned.add(key)
    return Kind.UNCHECKABLE
