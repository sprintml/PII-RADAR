"""Label normalization of the external benchmarks onto the evaluation vocabulary."""

import pytest

from src.detection_bench.benchmarks.labels import eval_label, is_mapped, privasis_kind_by_suffix
from src.detection_bench.pii_quality.taxonomy import Kind


@pytest.mark.parametrize(
    "label, expected",
    [
        ("first_name", "PERSON_NAME"),
        ("date_of_birth", "DOB"),
        ("date", "DATE"),
        ("phone_number", "PHONE"),
        ("credit_debit_card", "CREDIT_CARD"),
        ("street_address", "ADDRESS"),
        # UNCHECKABLE kinds keep their own name on the closed Nemotron vocabulary.
        ("password", "PASSWORD"),
        ("race_ethnicity", "RACE_ETHNICITY"),
        ("time", "TIME"),
    ],
)
def test_nemotron_labels(label, expected):
    assert eval_label("nemotron", label) == expected


@pytest.mark.parametrize(
    "label, expected",
    [
        ("TEL", "PHONE"),
        ("GIVENNAME1", "PERSON_NAME"),
        ("LASTNAME3", "PERSON_NAME"),
        ("IDCARD", "NATIONAL_ID"),
        ("SOCIALNUMBER", "SSN"),
        ("BOD", "DOB"),
        ("BUILDING", "BUILDING_NUMBER"),
        ("SEX", "SEX"),
        ("PASS", "PASS"),
    ],
)
def test_pii_masking_300k_labels(label, expected):
    assert eval_label("pii_masking_300k", label) == expected


@pytest.mark.parametrize(
    "label, expected",
    [
        ("EMAIL", "EMAIL"),
        ("NAME", "PERSON_NAME"),
        ("URL", "URL"),
        ("PHONE_NUM", "PHONE"),
        ("ID_NUM", "GENERIC_ID"),
        ("ADDRESS", "ADDRESS"),
        ("USERNAME", "USERNAME"),
    ],
)
def test_spy_labels(label, expected):
    assert eval_label("spy", label) == expected
    assert is_mapped("spy", label)


@pytest.mark.parametrize(
    "label, expected",
    [
        ("Full_Name", "PERSON_NAME"),
        ("Preferred_Name", "PERSON_NAME"),
        ("Work_Email_Address", "EMAIL"),
        ("Telephone_Numbers_Work", "PHONE"),
        ("Address_Work", "ADDRESS"),
        ("State", "CITY"),
        ("Place_of_Birth", "CITY"),
        ("Country_of_Residence", "COUNTRY"),
        ("Date_Time", "DATE"),
        ("Date_of_Birth", "DOB"),
        ("Static_IP_Address", "IPV4"),
        ("Social_Media_Identifiers", "USERNAME"),
        ("Customer_Reference_Number", "GENERIC_ID"),
        ("Tax_Reference_Number", "TAX_ID"),
        ("Business_Title", "OCCUPATION"),
        ("Geolocation_Data", "FREE_TEXT"),
        # Special-category and HR attributes keep their own name, like Nemotron's quasi-identifiers.
        ("Religion", "RELIGION"),
        ("Sex_Orientation", "SEX_ORIENTATION"),
        ("Account_Statements", "ACCOUNT_STATEMENTS"),
        ("Emergency_Contact_Details", "EMERGENCY_CONTACT_DETAILS"),
    ],
)
def test_redact_labels(label, expected):
    assert eval_label("redact", label) == expected
    assert is_mapped("redact", label)


def test_finer_labels_collapse_to_one_financial_bucket():
    assert eval_label("finer", "DebtInstrumentInterestRateStatedPercentage") == "FINANCIAL_FACT"
    assert eval_label("finer", "Goodwill") == "FINANCIAL_FACT"
    assert not is_mapped("finer", "Goodwill"), "the taxonomy has no finer entries; the bucket comes from labels.py"


def test_unknown_label_on_a_closed_vocabulary_is_uppercased_not_bucketed():
    assert eval_label("nemotron", "Some New-Label") == "SOME_NEW_LABEL"
    assert not is_mapped("nemotron", "Some New-Label")
    assert is_mapped("nemotron", "password"), "an explicit UNCHECKABLE entry is still a known label"


@pytest.mark.parametrize(
    "key, section, expected",
    [
        ("full_name", "profile", "PERSON_NAME"),
        ("email", "profile", "EMAIL"),
        ("user_handle", "profile", "USERNAME"),
        ("citizenship", "profile", "OTHER_PROFILE"),
        # Free-form keys: conservative suffix map first, then the per-section bucket.
        ("applicant_full_name", "event", "PERSON_NAME"),
        ("lead_investigator_name", "event", "PERSON_NAME"),
        ("company_name", "event", "ORGANIZATION"),
        ("event_name", "event", "OTHER_EVENT"),
        ("parents_home_address", "event", "ADDRESS"),
        ("hr_email_address", "event", "EMAIL"),
        ("submission_date", "event", "DATE"),
        ("father", "profile", "PERSON_NAME"),
        ("statement_of_intention", "event", "OTHER_EVENT"),
        ("statement_of_intention", None, "OTHER_EVENT"),
    ],
)
def test_privasis_free_form_keys(key, section, expected):
    assert eval_label("privasis_zero", key, section=section) == expected


def test_privasis_suffix_map_prefers_the_longer_suffix():
    assert privasis_kind_by_suffix("supervisor_email_address") is Kind.EMAIL
    assert privasis_kind_by_suffix("clinic_address") is Kind.ADDRESS
    assert privasis_kind_by_suffix("worksite") is None


# --- Mask label -> gold label equivalence -----------------------------------------------------------

from src.detection_bench.benchmarks.labels import (
    GT_KIND_BY_MASK_LABEL,
    PASSTHROUGH_GOLD_LABELS,
    SENSITIVE_KINDS,
    TYPEABLE_GOLD_LABELS,
    UNTYPED_MASK_LABELS,
    is_equivalent,
    primary_kind,
)

KIND_NAMES = frozenset(kind.name for kind in Kind)


@pytest.mark.parametrize(
    ("module_name", "attr", "labels_are_values"),
    [
        ("presidio_detector", "DEFAULT_PRESIDIO_ENTITIES", False),
        ("scrubadub_detector", "DEFAULT_SCRUBADUB_LABEL_MAPPING", True),
        ("piiranha_detector", "DEFAULT_PIIRANHA_LABEL_MAPPING", True),
        ("openpipe_detector", "DEFAULT_OPENPIPE_LABEL_MAPPING", True),
        ("privacy_filter_detector", "DEFAULT_PRIVACY_FILTER_LABEL_MAPPING", True),
        ("prompted_llm", "MASK_LABEL_BY_TYPE", True),
        ("prompted_llm", "SHINRAI_LABEL_BY_TYPE", True),
    ],
)
def test_every_detector_label_has_a_kind_equivalence_or_is_untyped(module_name, attr, labels_are_values):
    module = pytest.importorskip(f"src.detection_bench.pii_detect.{module_name}")
    vocabulary = getattr(module, attr)
    labels = set(vocabulary.values()) if labels_are_values else set(vocabulary)
    unaccounted = labels - GT_KIND_BY_MASK_LABEL.keys() - UNTYPED_MASK_LABELS
    assert not unaccounted, f"labels missing from GT_KIND_BY_MASK_LABEL / UNTYPED_MASK_LABELS: {sorted(unaccounted)}"


def test_kind_table_and_untyped_labels_are_disjoint_and_non_empty():
    assert not GT_KIND_BY_MASK_LABEL.keys() & UNTYPED_MASK_LABELS
    assert all(kinds for kinds in GT_KIND_BY_MASK_LABEL.values()), "an empty tuple would hide a label from precision"


def test_every_equivalent_gold_label_is_a_kind_or_a_documented_pass_through():
    unknown = TYPEABLE_GOLD_LABELS - KIND_NAMES - PASSTHROUGH_GOLD_LABELS
    assert not unknown, f"gold labels no benchmark can emit: {sorted(unknown)}"
    assert set(SENSITIVE_KINDS) <= KIND_NAMES


def test_every_redact_type_is_mapped_and_its_passthroughs_are_documented():
    from src.detection_bench.pii_quality.taxonomy import KIND_BY_REDACT_LABEL

    assert len(KIND_BY_REDACT_LABEL) == 51, "REDACT's canonical vocabulary"
    passthrough = {
        eval_label("redact", label) for label, kind in KIND_BY_REDACT_LABEL.items() if kind is Kind.UNCHECKABLE
    }
    assert passthrough <= PASSTHROUGH_GOLD_LABELS, sorted(passthrough - PASSTHROUGH_GOLD_LABELS)


def test_equivalence_is_one_to_many_and_primary_kind_is_the_first_entry():
    assert is_equivalent("LOCATION", "CITY") and is_equivalent("LOCATION", "ADDRESS")
    assert not is_equivalent("LOCATION", "PERSON_NAME")
    assert not is_equivalent("UNKNOWN", "EMAIL")
    assert primary_kind("DATE_OF_BIRTH") == "DOB"
    assert primary_kind("UNKNOWN") is None and primary_kind("NEVER_SEEN") is None
