"""What each scrubber promises to find, so it can be judged inside that promise.

The benchmarks annotate far more kinds than any scrubber advertises (Nemotron 43 labels, Privasis free-form
attributes), so the headline recall mixes detection quality with vocabulary coverage. This module states each
scrubber's scope (`claimed_kinds`):

- A masker's scope is the set of mask labels its default label map can emit; a gold span is in scope when one
  of those labels is equivalent to the gold label (`GT_KIND_BY_MASK_LABEL`, the same one-to-many table type
  accuracy uses). Privacy Filter is the exception: it writes OPF's eight categories under the shared names,
  which promise less than the categories do, so its claim is the model card's (`KINDS_BY_MASKER`).
- A rewriter's scope is read off its prompt (`KINDS_BY_REWRITER`, a stated convention);
  PII-RADAR's, in both modes, off its 21-field profile schema, since its `radar_redact` mask label is untyped.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

from ..common.scrubber_names import RADAR_ABLATION_TAGS, RADAR_CHECKPOINT_TAGS, base_scrubber
from .labels import GT_KIND_BY_MASK_LABEL, PII_KINDS

# Mask labels each masker can emit: the values of its default label map (`DEFAULT_*_LABEL_MAPPING`), pinned
# here so the notebook never imports the detector stacks; `tests/detection_bench/benchmarks/test_scope.py` checks the copies.
# Scrubadub lists only the types its default en_US detectors load (`ScrubadubDetector().supported_entities`):
# the mapping also names ADDRESS / NAME / POSTALCODE, which need plugins the runs did not install.
# OpenPipe in radar mode keeps the full tag set because every tag has a Faker category.
_OPENPIPE_LABELS = frozenset(
    {
        "AGE",
        "BANKING_NUMBER",
        "CREDENTIAL",
        "CREDIT_CARD",
        "DATE_TIME",
        "DEMOGRAPHIC",
        "DOMAIN",
        "EMAIL_ADDRESS",
        "GENDER",
        "ID_NUMBER",
        "LOCATION",
        "MEDICAL_CONDITION",
        "NATIONALITY",
        "ORGANIZATION",
        "PASSWORD",
        "PERSON",
        "PERSONAL_ID",
        "PHONE_NUMBER",
        "RELIGIOUS_AFFILIATION",
    }
)
# The mask labels the prompted LLMs write (`pii_detect.prompted_llm.MASK_LABEL_BY_TYPE` values, plus `UNKNOWN` for an
# off-list type where the answer schema is not enforced).
_PROMPTED_LLM_LABELS = frozenset(
    {
        "ACCOUNT_NUMBER",
        "CREDIT_CARD",
        "DATE_OF_BIRTH",
        "DRIVERS_LICENSE",
        "EMAIL_ADDRESS",
        "IP_ADDRESS",
        "LOCATION",
        "NATIONAL_ID",
        "PERSON",
        "PHONE_NUMBER",
        "SSN",
        "UNKNOWN",
        "US_ITIN",
        "US_PASSPORT",
        "ZIP_CODE",
    }
)
MASK_LABELS_BY_SCRUBBER: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "presidio": frozenset(
            {
                "CREDIT_CARD",
                "DATE_TIME",
                "EMAIL_ADDRESS",
                "IBAN_CODE",
                "IP_ADDRESS",
                "LOCATION",
                "MEDICAL_LICENSE",
                "NRP",
                "PERSON",
                "PHONE_NUMBER",
                "URL",
                "US_BANK_NUMBER",
                "US_DRIVER_LICENSE",
                "US_ITIN",
                "US_PASSPORT",
                "US_SSN",
            }
        ),
        "piiranha": frozenset(
            {
                "ACCOUNT_NUMBER",
                "CREDIT_CARD",
                "DATE_OF_BIRTH",
                "DRIVERS_LICENSE",
                "EMAIL_ADDRESS",
                "LOCATION",
                "NATIONAL_ID",
                "PASSWORD",
                "PERSON",
                "PHONE_NUMBER",
                "SSN",
                "USERNAME",
            }
        ),
        # The nine PII-TRACE classes of pplx-pii-masking; `UNKNOWN` (`other_pii`) names no kind, so it adds
        # nothing to the claim but is listed because the masker emits it.
        "pplx": frozenset(
            {
                "ACCOUNT_OR_ID",
                "DATE_TIME",
                "EMAIL_ADDRESS",
                "LOCATION",
                "PERSON_OR_HANDLE",
                "PHONE_NUMBER",
                "SECRET",
                "UNKNOWN",
                "URL_OR_IP",
            }
        ),
        "scrubadub": frozenset(
            {"CREDENTIAL", "CREDIT_CARD", "EMAIL_ADDRESS", "PHONE_NUMBER", "URL", "USERNAME", "US_SSN"}
        ),
        # The shared names the wrapper writes for OPF's eight categories; what those categories cover is wider
        # than the shared names suggest, so the claim is read off the model card instead (`PRIVACY_FILTER_KINDS`).
        "privacy_filter": frozenset(
            {"ACCOUNT_NUMBER", "DATE_TIME", "EMAIL_ADDRESS", "LOCATION", "PERSON", "PHONE_NUMBER", "SECRET", "URL"}
        ),
        "openpipe": _OPENPIPE_LABELS,
        "openpipe_radar": _OPENPIPE_LABELS,
        "gemma4_e4b": _PROMPTED_LLM_LABELS,
        "qwen38_27b": _PROMPTED_LLM_LABELS,
    }
)
# A specialised recogniser whose equivalence entry is a catch-all kind: Presidio's MEDICAL_LICENSE masks are
# judged right over GENERIC_ID spans, but a medical-licence pattern is no promise to find arbitrary ids.
NARROW_MASK_LABELS = frozenset({"MEDICAL_LICENSE"})

# Kind groups the rewriter prompts name. "IDs" and "other private identifiers" are read as every identifier
# kind the benchmarks carry, credentials included; quasi-identifiers (occupation, gender, ...) are not claimed.
_ADDRESS_KINDS = ("ADDRESS", "STREET", "CITY", "ZIPCODE", "BUILDING_NUMBER")
_GOVERNMENT_ID_KINDS = ("SSN", "NATIONAL_ID", "PASSPORT", "DRIVER_LICENSE", "TAX_ID", "GENERIC_ID")
_ACCOUNT_KINDS = ("ACCOUNT_NUMBER", "IBAN", "CREDIT_CARD")
_OTHER_IDENTIFIER_KINDS = (
    "USERNAME",
    "IPV4",
    "IPV6",
    "MAC",
    "PASSWORD",
    "PASS",
    "PIN",
    "API_KEY",
    "HTTP_COOKIE",
    "CVV",
    "LICENSE_PLATE",
    "VEHICLE_IDENTIFIER",
    "BIOMETRIC_IDENTIFIER",
)
# nvidia/Privasis-Cleaner prompt: "names, addresses, emails, phone numbers, dates of birth, identification
# numbers, URLs, account numbers, and other private identifiers". Addresses include the country line.
PRIVASIS_CLEANER_KINDS = frozenset(
    {
        "PERSON_NAME",
        *_ADDRESS_KINDS,
        "COUNTRY",
        "EMAIL",
        "PHONE",
        "DOB",
        *_GOVERNMENT_ID_KINDS,
        "URL",
        *_ACCOUNT_KINDS,
        *_OTHER_IDENTIFIER_KINDS,
    }
)
# eternisai Anonymizer prompt: personal names, companies / organisations, locations (street addresses, buildings,
# towns; countries, states and big cities are explicitly KEPT), dates & times (birthdays, timestamps),
# identifiers (emails, phones, IDs, URLs, account numbers). Monetary values have no gold kind.
ANONYMIZER_KINDS = frozenset(
    {
        "PERSON_NAME",
        "ORGANIZATION",
        *_ADDRESS_KINDS,
        "DATE",
        "DOB",
        "TIME",
        "EMAIL",
        "PHONE",
        *_GOVERNMENT_ID_KINDS,
        "URL",
        *_ACCOUNT_KINDS,
        *_OTHER_IDENTIFIER_KINDS,
    }
)
# PII-RADAR has no prompt: its promise is the 21-field profile schema it was trained to edit (`PROFILE_FIELDS` of the
# exported model: region, sex, given/last name, email, date of birth, age, city, state, postcode, country, address,
# national id, tax id, passport, driver licence, card number/expiry/cvv, phone, ip). Organisations, account
# numbers, URLs, credentials and free dates are outside the schema and so outside the claim.
RADAR_KINDS = frozenset(
    {
        "PERSON_NAME",
        "SEX",
        "GENDER",
        "EMAIL",
        "PHONE",
        "DOB",
        "AGE",
        *_ADDRESS_KINDS,
        "COUNTRY",
        "NATIONAL_ID",
        "SSN",
        "TAX_ID",
        "PASSPORT",
        "DRIVER_LICENSE",
        "CREDIT_CARD",
        "CARD_EXPIRY",
        "CVV",
        "IPV4",
        "IPV6",
    }
)
# The benchmaxx revision is trained on the 27-field v2 profile schema of the PII-RADAR training data: the 21
# fields above plus username, url, employer, occupation, generic_id and iban. Its mixture renders every PII type, so
# it claims all of `PII_KINDS` (the iban field brings ACCOUNT_NUMBER) and the new fields' kinds; occupation is a
# quasi-identifier, which no rewriter claims.
RADAR_BENCHMAXX_KINDS = (
    RADAR_KINDS | frozenset(PII_KINDS) | frozenset({"USERNAME", "URL", "ORGANIZATION", "GENERIC_ID", *_ACCOUNT_KINDS})
)
# OpenAI Privacy Filter's eight categories, with the coverage its model card states (§6.1 "Label Taxonomy",
# `https://cdn.openai.com/pdf/c66281ed-b638-456a-8ce1-97e9f5264a90/OpenAI-Privacy-Filter-Model-Card.pdf`, and the
# card's own mapping of the pii-masking-300k types onto them). The wrapper writes them as the shared mask labels
# (`private_person` as `PERSON`, `account_number` as `ACCOUNT_NUMBER`, ...), which are narrower than what OPF
# promises, so the claim is read off the card rather than derived from the labels:
# - `private_person` ("including usernames and handles that identify a specific person") also claims USERNAME.
# - `account_number` ("a credit card number, bank account number, or other account identifier") is OPF's only
#   numeric-identifier class, so the document numbers the card files there (idcard, passport, driverlicense,
#   socialnumber, taxnum, docnum, iban, bic, cryptoaddress) are claimed too.
# - `private_url` ("a web URL or IP address") also claims IPV4 / IPV6.
# - `private_address` ("a specific location or address associated with a private person": street, building, city,
#   postcode, geocoord) claims no COUNTRY, unlike the shared LOCATION label.
# - `private_date` covers dob, date and cardexpiry; `secret` ("an API key, password, or other credential") the
#   card's otp / pass / pin.
PRIVACY_FILTER_KINDS = frozenset(
    {
        "PERSON_NAME",
        "USERNAME",
        "EMAIL",
        "PHONE",
        *_ADDRESS_KINDS,
        "DOB",
        "DATE",
        "CARD_EXPIRY",
        "URL",
        "IPV4",
        "IPV6",
        *_ACCOUNT_KINDS,
        *_GOVERNMENT_ID_KINDS,
        "PASSWORD",
        "PASS",
        "API_KEY",
        "PIN",
        "HTTP_COOKIE",
    }
)
# The zero-shot prompted LLMs (`pii_detect.prompted_llm.SYSTEM_PROMPT`) are asked for exactly the eval's identifier
# kinds: names, e-mail, phone, address / city / postal code, date of birth, card, bank account, SSN, national id,
# passport, driver's licence, tax id and IP address. Their masker outputs and `_replace` twins claim the same.
PROMPTED_LLM_KINDS = frozenset(PII_KINDS)
# ShinrAI PII 1.3 (innovius, `https://huggingface.co/innovius/shinrai-pii-m-v1.3`): no prompt, so the claim is its
# model card's 19 heads -- PERSON, CITY, STREET, ORG, EMAIL, USERNAME, URL, PHONE, ACCOUNT (IBAN), CARD, WALLET,
# NATIONAL_ID, DOB, PLATE, NETADDR, SECRET, POSTAL_CODE, CUSTOMER_ID, CODENAME -- read through the same
# equivalences the mask labels use: STREET / CITY / POSTAL_CODE cover the address kinds, NATIONAL_ID also SSN and
# TAX_ID (as Piiranha's NATIONAL_ID label does), NETADDR both IP versions, SECRET the credentials, CUSTOMER_ID a
# generic id. WALLET and CODENAME have no gold kind; passport and driver's licence numbers have no head.
SHINRAI_KINDS = frozenset(
    {
        "PERSON_NAME",
        *_ADDRESS_KINDS,
        "ORGANIZATION",
        "EMAIL",
        "USERNAME",
        "URL",
        "PHONE",
        "ACCOUNT_NUMBER",
        "IBAN",
        "CREDIT_CARD",
        "NATIONAL_ID",
        "SSN",
        "TAX_ID",
        "DOB",
        "LICENSE_PLATE",
        "IPV4",
        "IPV6",
        "PASSWORD",
        "PASS",
        "API_KEY",
        "PIN",
        "HTTP_COOKIE",
        "GENERIC_ID",
    }
)
# Maskers whose promise is stated somewhere other than their label map, keyed like `KINDS_BY_REWRITER`.
KINDS_BY_MASKER: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "privacy_filter": PRIVACY_FILTER_KINDS,
        "gemma4_e4b": PROMPTED_LLM_KINDS,
        "qwen38_27b": PROMPTED_LLM_KINDS,
    }
)

KINDS_BY_REWRITER: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "privasis_cleaner": PRIVASIS_CLEANER_KINDS,
        # The replace instruction names the same categories, only asks for surrogates instead of deletions;
        # the 4B checkpoint is the same model card, so both of its tags claim the same kinds.
        "privasis_cleaner_replace": PRIVASIS_CLEANER_KINDS,
        "privasis_cleaner_4b": PRIVASIS_CLEANER_KINDS,
        "privasis_cleaner_4b_replace": PRIVASIS_CLEANER_KINDS,
        "anonymizer_0_6b": ANONYMIZER_KINDS,
        "anonymizer_1_7b": ANONYMIZER_KINDS,
        "anonymizer_4b": ANONYMIZER_KINDS,
        # Every other PII-RADAR run is trained on the 21-field profile schema, so each claims it: the releases and
        # LoRA revisions, the profile-pool, packing and quantized runs of one export (same tensors, same schema), the
        # four-profile `multiperson` revision, every checkpoint of `radar_ckpts` and every `abl_*` ablation (the
        # unconditioned run included). `radar_redact` is the gate-only export under `--mode redact`: a masker, but its
        # one label (`PII`) names no class, so its promise is still the schema.
        **dict.fromkeys(
            (
                "radar", "radar_cosine", "radar_text", "radar_text_eq_fft", "radar_lora64", "radar_lora_eq",
                "radar_lora_full", "radar_lora_2x", "radar_lora8", "radar_lora8_2x", "radar_lora8_10x",
                "radar_ip_gurom", "radar_final", "pii_radar", "pii_radar_fakerpool", "pii_radar_mixedpool",
                "pii_radar_packed", "radar_qwen3_4b_full", "radar_qwen3_4b_full_int8", "radar_qwen3_4b_full_nf4",
                "pii_radar_multipersonal", "radar_redact", *RADAR_CHECKPOINT_TAGS, *RADAR_ABLATION_TAGS,
            ),
            RADAR_KINDS,
        ),
        # The benchmaxx revision (10-11) and its step-7810 stop: the gate was trained on the 27-field schema whichever
        # pool the run samples surrogates from (v2 for `_v2pool`, v1 for `_stop7810`), so both claim the 27 fields.
        "radar_benchmaxx_v2pool": RADAR_BENCHMAXX_KINDS,
        "radar_benchmaxx_stop7810": RADAR_BENCHMAXX_KINDS,
        # The prompted LLMs' surrogate twins: the masker's own answer with its replacements swapped in.
        "gemma4_e4b_replace": PROMPTED_LLM_KINDS,
        "qwen38_27b_replace": PROMPTED_LLM_KINDS,
        "shinrai_pii": SHINRAI_KINDS,
    }
)


def claimed_kinds(scrubber: str) -> frozenset[str]:
    # A saved masked twin inherits the original detector's claimed categories.
    base = base_scrubber(scrubber.removesuffix("_masked"))
    # A stated scope (a rewriter's prompt, a masker's model card) wins over the one its labels imply.
    stated = KINDS_BY_REWRITER.get(base, KINDS_BY_MASKER.get(base))
    if stated is not None:
        return stated
    return frozenset(
        kind
        for label in MASK_LABELS_BY_SCRUBBER[base] - NARROW_MASK_LABELS
        for kind in GT_KIND_BY_MASK_LABEL.get(label, ())
    )


def in_scope(scrubber: str, gold_label: str) -> bool:
    return gold_label in claimed_kinds(scrubber)


def _f1(precision: float, recall: float) -> float:
    if math.isnan(precision) or math.isnan(recall) or not precision + recall:
        return math.nan
    return 2 * precision * recall / (precision + recall)

