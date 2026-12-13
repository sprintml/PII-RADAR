"""Gold spans that annotate no personal data are retired into `ignore_spans` before scoring."""

import pytest

from src.detection_bench.benchmarks.gold_anchor import UNCHANGED, anchor_record
from src.detection_bench.benchmarks.gold_sensitivity import (
    NON_PII,
    annotates_non_pii,
    is_incomplete_dob,
    is_postal_address,
)


@pytest.mark.parametrize(
    ("value", "incomplete"),
    [
        ("January/88", True),
        ("May/46", True),
        ("oktober 1954", True),
        ("Feb. 1960", True),
        ("automne 1989", True),
        ("11/1992", True),
        ("1992-11", True),
        ("1958", True),
        ("February 28", True),
        ("28 February", True),
        ("28. Feb.", True),
        ("1987-06-23", False),
        ("23 June 1987", False),
        ("June 23, 1987", False),
        ("06/23/87", False),
        ("1987.06.23.", False),
        ("two weeks ago", False),
        ("65 now", False),
        ("69th birthday", False),
    ],
)
def test_a_dob_missing_its_day_or_its_year_is_incomplete(value, incomplete):
    assert is_incomplete_dob(value) is incomplete


@pytest.mark.parametrize(
    ("value", "source_label", "postal"),
    [
        ("4B, Samanvay Towers, Navrangpura, Ahmedabad, Gujarat - 380009", "address", True),
        ("23 Samsenthai Rd.", "residence_address", True),
        ("Tokyo 100-8956, Japan", "court_address", True),
        ("AHMEDABAD", "address", False),
        ("Cedars-Sinai Medical Center", "worksite_address", False),
        ("Helsingin Sanomat", "residence", False),
        ("600086", "address", False),
        ("IP Address: 193.194.167.22", "ip_address", False),
        ("moved 2022-03-10 at approximately 16:45 EET", "date_moved_to_current_address", False),
        ("H.No. 2189, Gali No. 5, Shastri Nagar, Chandigarh 160002", "document_checklist_proof_of_address", True),
    ],
)
def test_a_privasis_address_is_postal_when_a_number_stands_next_to_a_word(value, source_label, postal):
    assert is_postal_address(value, source_label) is postal


@pytest.mark.parametrize(
    ("benchmark", "span", "non_pii"),
    [
        # 300k: house numbers and states go, unit designators and city names stay.
        ("pii_masking_300k_validation", {"label": "BUILDING_NUMBER", "value": "617", "source_label": "BUILDING"}, True),
        ("pii_masking_300k_validation", {"label": "CITY", "value": "ENG", "source_label": "STATE"}, True),
        ("pii_masking_300k_validation", {"label": "CITY", "value": "Toscana", "source_label": "STATE"}, True),
        ("pii_masking_300k_validation", {"label": "CITY", "value": "Doncaster", "source_label": "CITY"}, False),
        ("pii_masking_300k_validation", {"label": "ADDRESS", "value": "Apt 42", "source_label": "SECADDRESS"}, False),
        # Privasis: every CITY, and every ADDRESS that is not a postal address.
        ("privasis_zero_hard", {"label": "CITY", "value": "Kenya's public health sector", "source_label": "location"}, True),
        ("privasis_zero_vanilla", {"label": "CITY", "value": "Amman", "source_label": "city"}, True),
        ("privasis_zero_hard", {"label": "ADDRESS", "value": "NAVRANGPURA", "source_label": "address"}, True),
        ("privasis_zero_hard", {"label": "ADDRESS", "value": "12 King David St, Jerusalem", "source_label": "address"}, False),
        # REDACT: the birthplace phrase goes, plain places and every address stay.
        ("redact_full", {"label": "CITY", "value": "nato a Firenze", "source_label": "Place_of_Birth"}, True),
        ("redact_full", {"label": "CITY", "value": "KY", "source_label": "State"}, False),
        ("redact_full", {"label": "CITY", "value": "Lyngby Campus, bygning 4", "source_label": "Location"}, False),
        ("redact_full", {"label": "ADDRESS", "value": "臺北市中正區博愛路166號7樓", "source_label": "Address_Work"}, False),
        # An incomplete DOB goes on every benchmark; other benchmarks have no rule of their own.
        ("nemotron_test", {"label": "DOB", "value": "1958", "source_label": "date_of_birth"}, True),
        ("nemotron_test", {"label": "CITY", "value": "ENG", "source_label": "STATE"}, False),
        ("not_a_benchmark", {"label": "BUILDING_NUMBER", "value": "617", "source_label": "BUILDING"}, False),
    ],
)
def test_annotates_non_pii_per_benchmark(benchmark, span, non_pii):
    assert annotates_non_pii(span, benchmark) is non_pii


def test_anchor_record_retires_non_pii_spans_into_ignore_spans_after_anchoring():
    text = "617 Montague Road, Doncaster, ENG. Born January/88, DOB 1961-02-01."
    spans = [
        {"start": 0, "end": 3, "label": "BUILDING_NUMBER", "value": "617", "source_label": "BUILDING"},
        {"start": 19, "end": 28, "label": "CITY", "value": "Doncaster", "source_label": "CITY"},
        {"start": 30, "end": 33, "label": "CITY", "value": "ENG", "source_label": "STATE"},
        {"start": 35, "end": 50, "label": "DOB", "value": "Born January/88", "source_label": "BOD"},
        {"start": 56, "end": 66, "label": "DOB", "value": "1961-02-01", "source_label": "BOD"},
    ]
    assert [text[s["start"] : s["end"]] for s in spans] == [s["value"] for s in spans]
    anchored, changes = anchor_record({"text": text, "spans": spans, "ignore_spans": []}, "pii_masking_300k_validation")
    assert [s["value"] for s in anchored["spans"]] == ["Doncaster", "1961-02-01"]
    # The incomplete-date rule reads the anchored value, so the leading word does not hide the missing day.
    assert [(s["value"], s["start"]) for s in anchored["ignore_spans"]] == [("617", 0), ("ENG", 30), ("January/88", 40)]
    assert changes == {
        ("BUILDING_NUMBER", NON_PII): 1,
        ("CITY", NON_PII): 1,
        ("CITY", UNCHANGED): 1,
        ("DOB", NON_PII): 1,
        ("DOB", UNCHANGED): 1,
    }
