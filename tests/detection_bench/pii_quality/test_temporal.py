"""Date, birthdate and age checks, against a frozen reference date."""

import pytest

from src.detection_bench.pii_quality.registry import validate_value
from src.detection_bench.pii_quality.taxonomy import Kind
from src.detection_bench.pii_quality.verdict import Status


@pytest.mark.parametrize(
    "value, expected_status, expected_check",
    [
        ("1989-06-13", Status.VALID, None),
        ("13/06/1989", Status.VALID, None),
        ("13.06.1989", Status.VALID, None),
        ("June 13, 1989", Status.VALID, None),
        # A date that does not exist is a different defect from one we cannot parse.
        ("31/02/1990", Status.INVALID, "calendar_valid"),
        ("2023-02-30", Status.INVALID, "calendar_valid"),
        ("1850-01-01", Status.INVALID, "plausible_range"),
        ("2099-01-01", Status.INVALID, "plausible_range"),
        ("sometime last spring", Status.INVALID, "date_parse"),
    ],
)
def test_date_of_birth(make_context, value, expected_status, expected_check):
    verdict = validate_value(value, make_context(Kind.DOB))
    assert verdict.status is expected_status
    if expected_check is not None:
        assert expected_check in {c.name for c in verdict.checks if c.status is expected_status}


def test_ambiguous_day_month_is_recorded_but_not_a_failure(make_context):
    """`05/06/1989` reads two ways; both are real dates, so the reading is noted, not rejected."""
    verdict = validate_value("05/06/1989", make_context(Kind.DOB))
    assert verdict.status is Status.VALID
    assert "ambiguous_dmy" in {c.name for c in verdict.checks}


def test_dob_agreeing_with_a_stated_age_is_valid(make_context):
    context = make_context(Kind.DOB, sibling_values={Kind.AGE: ("36",)})
    assert validate_value("1989-06-13", context).status is Status.VALID


def test_dob_contradicting_a_stated_age_is_suspect_not_invalid(make_context):
    """Narrative dates drift from document dates, so a mismatch is a flag, not a deletion."""
    context = make_context(Kind.DOB, sibling_values={Kind.AGE: ("22",)})
    verdict = validate_value("1989-06-13", context)
    assert verdict.status is Status.SUSPECT
    assert "dob_age_consistent" in {c.name for c in verdict.checks if c.status is Status.SUSPECT}


def test_dob_without_a_stated_age_omits_the_cross_field_check(make_context):
    """An advisory check with nothing to compare against must not drag the value to UNCHECKED."""
    verdict = validate_value("1989-06-13", make_context(Kind.DOB))
    assert verdict.status is Status.VALID
    assert "dob_age_consistent" not in {c.name for c in verdict.checks}


@pytest.mark.parametrize(
    "value, expected_status",
    [("34", Status.VALID), ("1", Status.VALID), ("0", Status.INVALID), ("205", Status.INVALID), ("old", Status.INVALID)],
)
def test_age(make_context, value, expected_status):
    assert validate_value(value, make_context(Kind.AGE)).status is expected_status


@pytest.mark.parametrize(
    "value, expected_status",
    [
        # Real values from data/detection_bench/profiles/mock_profiles.json and data/detection_bench/ours/en/full_meta.json.
        ("08/29", Status.VALID),
        ("05/34", Status.VALID),
        ("12/2030", Status.VALID),
        ("01/20", Status.SUSPECT),  # already expired
        ("13/29", Status.INVALID),  # no month 13
        ("08/99", Status.INVALID),  # further out than any card is issued for
        ("2029-08-01", Status.INVALID),  # a calendar date is not an expiry
    ],
)
def test_card_expiry(make_context, value, expected_status):
    """Card expiries are MM/YY. Routing them through the date parser marked all 27,500 invalid."""
    assert validate_value(value, make_context(Kind.CARD_EXPIRY)).status is expected_status
