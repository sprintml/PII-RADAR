"""The `Kind` taxonomy and the per-dataset label maps onto it."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from ..common.labels import ADDRESS_LABEL, PRIVASIS_KEY_TO_LABEL, UNIFIED_NAME_LABEL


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
        Kind.EMAIL, Kind.PHONE, Kind.CREDIT_CARD, Kind.IBAN, Kind.ACCOUNT_NUMBER, Kind.SSN, Kind.NATIONAL_ID,
        Kind.PASSPORT, Kind.DRIVER_LICENSE, Kind.TAX_ID, Kind.GENERIC_ID, Kind.IPV4, Kind.IPV6, Kind.MAC, Kind.URL,
        Kind.DATE, Kind.DOB, Kind.CARD_EXPIRY, Kind.AGE, Kind.ZIPCODE, Kind.BUILDING_NUMBER,
    }
)


def _labels(kind: Kind, labels: str) -> dict[str, Kind]:
    """Every whitespace-separated label in `labels`, mapped to `kind`."""
    return dict.fromkeys(labels.split(), kind)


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
        **_labels(Kind.DOB, "DATEOFBIRTH BOD"),
        **_labels(Kind.IPV4, "IP IPV4"),
        "IPV6": Kind.IPV6,
        **_labels(Kind.MAC, "MAC MACADDRESS"),
        **_labels(Kind.ACCOUNT_NUMBER, "ACCOUNTNUM BITCOINADDRESS"),
        "IBAN": Kind.IBAN,
        "COUNTRY": Kind.COUNTRY,
        "STATE": Kind.CITY,
        "SECADDRESS": Kind.ADDRESS,
        "EXPIRYDATE": Kind.CARD_EXPIRY,
        **_labels(Kind.GENERIC_ID, "PHONEIMEI POLICYNUM"),
        **_labels(Kind.PERSON_NAME, "MIDDLENAME DOCTORNAME PATIENTNAME"),
        **_labels(Kind.FREE_TEXT, "ACCOUNTNAME GEOCOORD NEARBYGPSCOORDINATE USERAGENT"),
        **_labels(Kind.OCCUPATION, "JOBTITLE JOBAREA JOBTYPE"),
        **_labels(
            Kind.ORGANIZATION,
            "ORGANIZATION ORGANISATION COMPANY_NAME BUILDING BANKNAME CREDITCARDISSUER HOSPITALNAME SCHOOLNAME "
            "INSURANCENAME",
        ),
        **_labels(
            Kind.UNCHECKABLE,
            "PASSWORD TITLE SEX GENDER SEXUALORIENTATION RELIGION ETHNICITY POLITICALVIEW MARITALSTATUS TIME AMOUNT "
            "CURRENCY CURRENCYCODE CURRENCYNAME CURRENCYSYMBOL SALARY WEIGHT HEIGHT EYECOLOR ALLERGIES "
            "MEDICALCONDITION BLOODTYPE VEHICLEVRM VEHICLEVIN PIN CREDITCARDCVV LANGUAGE NUMBER ORDINALDIRECTION "
            "PREFIX SUFFIX TIMEZONE AIRPORTCODE MEDICATION",
        ),
    }
)

# ai4privacy/pii-masking-300k renames part of the upstream vocabulary and numbers repeated name parts.
KIND_BY_PII_MASKING_300K_LABEL = MappingProxyType(
    {
        **KIND_BY_OPENPII_UPSTREAM_LABEL,
        # 300k files birthdates under BOD, so its DATE is a generic date -- not the corpus rule inherited above.
        "DATE": Kind.DATE,
        **_labels(Kind.PERSON_NAME, "GIVENNAME1 GIVENNAME2 LASTNAME1 LASTNAME2 LASTNAME3"),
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

# nvidia/Nemotron-PII labels are snake_case. gretelai/gretel-pii-masking-en-v1 entity types use the same vocabulary.
KIND_BY_NEMOTRON_LABEL = MappingProxyType(
    {
        **_labels(Kind.PERSON_NAME, "first_name middle_name last_name name full_name"),
        **_labels(Kind.USERNAME, "username user_name"),
        **_labels(Kind.EMAIL, "email email_address"),
        **_labels(Kind.PHONE, "phone_number fax_number"),
        "date_of_birth": Kind.DOB,
        **_labels(Kind.DATE, "date date_time"),
        "age": Kind.AGE,
        # Despite the name `street_address` mostly holds whole addresses with postcode and city.
        **_labels(Kind.ADDRESS, "street_address address"),
        **_labels(Kind.CITY, "city state county"),
        "country": Kind.COUNTRY,
        **_labels(Kind.ZIPCODE, "postcode zip_code postal_code"),
        **_labels(Kind.SSN, "ssn social_security_number"),
        "national_id": Kind.NATIONAL_ID,
        "passport_number": Kind.PASSPORT,
        **_labels(Kind.DRIVER_LICENSE, "driver_license_number drivers_license_number"),
        "tax_id": Kind.TAX_ID,
        **_labels(Kind.CREDIT_CARD, "credit_card_number credit_debit_card"),
        **_labels(Kind.ACCOUNT_NUMBER, "bank_account_number bank_routing_number account_number"),
        "iban": Kind.IBAN,
        **_labels(
            Kind.GENERIC_ID,
            "swift_bic unique_identifier unique_id customer_id employee_id certificate_license_number "
            "medical_record_number health_plan_beneficiary_number device_identifier",
        ),
        **_labels(Kind.IPV4, "ipv4 ip_address"),
        "ipv6": Kind.IPV6,
        "mac_address": Kind.MAC,
        "url": Kind.URL,
        **_labels(Kind.ORGANIZATION, "company_name organization"),
        **_labels(Kind.OCCUPATION, "job_title occupation"),
        "coordinate": Kind.FREE_TEXT,
        **_labels(
            Kind.UNCHECKABLE,
            "employment_status gender marital_status nationality medical_condition biometric_identifier time cvv pin "
            "api_key password license_plate vehicle_identifier blood_type education_level language race_ethnicity "
            "religious_belief political_view sexuality http_cookie",
        ),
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
        **_labels(Kind.PERSON_NAME, "given_name given_name_latin last_name_latin"),
        "street": Kind.STREET,
        "building_number": Kind.BUILDING_NUMBER,
        "state": Kind.FREE_TEXT,
        "employer": Kind.ORGANIZATION,
        "passport": Kind.PASSPORT,
        "driver_license": Kind.DRIVER_LICENSE,
        "card_expiry": Kind.CARD_EXPIRY,
        "sex": Kind.UNCHECKABLE,
    }
)

# Mockaroo field types. `address` is number plus street, so ADDRESS rather than STREET; `state` is
# FREE_TEXT as in the synth profiles; `ssn` is US-format whatever the row's country, so it is
# graded against the stated region and comes back UNCHECKED outside the US, CA and CH.
KIND_BY_MOCKAROO_LABEL = MappingProxyType(
    {
        **_labels(Kind.PERSON_NAME, "first_name last_name"),
        "email": Kind.EMAIL,
        "country": Kind.COUNTRY,
        **_labels(Kind.ZIPCODE, "postal_code zipcode"),
        **_labels(
            Kind.PHONE, "phone_number mobile_phone home_phone work_phone fax_number intl_phone other_phone voip_phone"
        ),
        "birthdate": Kind.DOB,
        "address": Kind.ADDRESS,
        "city": Kind.CITY,
        "state": Kind.FREE_TEXT,
        "ssn": Kind.SSN,
        "job_title": Kind.OCCUPATION,
        **_labels(Kind.ORGANIZATION, "company_name bank_name"),
        "credit_card_number": Kind.CREDIT_CARD,
        "ip_address": Kind.IPV4,
        **_labels(Kind.UNCHECKABLE, "gender preferred_phone_type phone_extension password"),
        # Added by `commands.enrich_mockaroo_profiles`; absent from the raw CSV.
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
        **_labels(Kind.PERSON_NAME, "Full_Name First_Given_Name Last_Family_Name Preferred_Name"),
        **_labels(Kind.EMAIL, "Personal_Email_Address Work_Email_Address"),
        **_labels(Kind.PHONE, "Telephone_Numbers_Personal Telephone_Numbers_Work"),
        **_labels(Kind.ADDRESS, "Address_Personal Address_Work"),
        **_labels(Kind.CITY, "City State Location Place_of_Birth"),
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
        **_labels(Kind.GENERIC_ID, "Employee_ID_Number Customer_Reference_Number Building_Badge_Card_Number"),
        "Geolocation_Data": Kind.FREE_TEXT,
        **_labels(
            Kind.UNCHECKABLE,
            "Account_Statements Password Gender Marital_Status Nationality Citizenship_Status Religion Political_Party "
            "Sex_Orientation Trade_Union_Membership PEP_Status Crime Medical_Information Allergy_Information "
            "Sickness_Day_Records Disciplinary_Action Performance_Assessment Professional_Background "
            "Compensation_and_Salary Emergency_Contact_Details",
        ),
    }
)

KIND_BY_LABEL_BY_DATASET: Mapping[str, Mapping[str, Kind]] = MappingProxyType(
    {
        "corpora": KIND_BY_CORPUS_LABEL,
        **dict.fromkeys(
            ("mockaroo_profiles", "mockaroo_profiles_hq", "mockaroo_profiles_10m_hq"), KIND_BY_MOCKAROO_LABEL
        ),
        **dict.fromkeys(
            (
                "synth_profiles", "synth_profiles_sample", "synth_profiles_radar", "synth_profiles_radar_hq",
                "synth_profiles_10m", "synth_profiles_10m_hq",
            ),
            KIND_BY_SYNTH_PROFILE_LABEL,
        ),
        "openpii_upstream": KIND_BY_OPENPII_UPSTREAM_LABEL,
        "pii_masking_300k": KIND_BY_PII_MASKING_300K_LABEL,
        # Privasis keys route through the key -> corpus-label map, extended with profile and
        # event-section keys.
        "privasis_zero": MappingProxyType(
            {
                **{key: KIND_BY_CORPUS_LABEL[label] for key, label in PRIVASIS_KEY_TO_LABEL.items()},
                **_labels(Kind.PERSON_NAME, "first_name last_name full_name"),
                "id_number": Kind.NATIONAL_ID,
                "employee_id": Kind.GENERIC_ID,
                "user_handle": Kind.USERNAME,
                "url": Kind.URL,
                "position": Kind.OCCUPATION,
                "company": Kind.ORGANIZATION,
                "city": Kind.CITY,
                **_labels(Kind.ZIPCODE, "postcode zipcode"),
                "country": Kind.COUNTRY,
                **_labels(Kind.UNCHECKABLE, "sex blood_type ethnicity id_type"),
                # Frequent keys of the hard / vanilla eval configs' span annotations that the
                # key -> corpus-label map above does not already cover.
                "name": Kind.PERSON_NAME,
                "national_id": Kind.NATIONAL_ID,
                "location": Kind.CITY,
                "residence": Kind.ADDRESS,
                "occupation": Kind.OCCUPATION,
                **_labels(
                    Kind.UNCHECKABLE, "nationality citizenship native_language marital_status contact income_class"
                ),
            }
        ),
        "nemotron": KIND_BY_NEMOTRON_LABEL,
        "gretel": KIND_BY_NEMOTRON_LABEL,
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
                **_labels(Kind.PERSON_NAME, "FIRSTNAME LASTNAME"),
                "COMPANYNAME": Kind.ORGANIZATION,
                **_labels(Kind.ACCOUNT_NUMBER, "ACCOUNTNUMBER ETHEREUMADDRESS LITECOINADDRESS"),
                "PHONENUMBER": Kind.PHONE,
                "DOB": Kind.DOB,
                "BUILDINGNUMBER": Kind.BUILDING_NUMBER,
                "SECONDARYADDRESS": Kind.ADDRESS,
                "COUNTY": Kind.CITY,
                "BIC": Kind.GENERIC_ID,
                "MASKEDNUMBER": Kind.UNCHECKABLE,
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
                **_labels(Kind.PERSON_NAME, "name given_name first_name last_name"),
                "email": Kind.EMAIL,
                "phone_number": Kind.PHONE,
                "credit_card_number": Kind.CREDIT_CARD,
                **_labels(Kind.IPV4, "ip_address public_ipv4"),
                "mac_address": Kind.MAC,
                "social_security_number": Kind.SSN,
                "birthdate": Kind.DOB,
                "age": Kind.AGE,
                "occupation": Kind.OCCUPATION,
                "company": Kind.ORGANIZATION,
                "id": Kind.GENERIC_ID,
                "expire": Kind.CARD_EXPIRY,
                "birth_city": Kind.CITY,
                "birth_country": Kind.COUNTRY,
                **_labels(Kind.UNCHECKABLE, "sex gender ethnicity cvv blood_type"),
            }
        ),
    }
)


def kind_for(dataset: str, label: str, *, warned: set[str] | None = None) -> Kind:
    """Map a dataset-specific label onto a `Kind`; unmapped labels become UNCHECKABLE and are recorded in `warned`."""
    label_map = KIND_BY_LABEL_BY_DATASET.get(dataset, {})
    kind = label_map.get(label) or label_map.get(label.upper()) or label_map.get(label.lower())
    if kind is not None:
        return kind
    if warned is not None:
        warned.add(f"{dataset}:{label}")
    return Kind.UNCHECKABLE
