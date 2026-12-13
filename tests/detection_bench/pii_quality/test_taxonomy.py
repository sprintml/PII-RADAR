"""Label lookup."""

from src.detection_bench.pii_quality.taxonomy import Kind, kind_for


def test_unmapped_labels_become_uncheckable_and_are_recorded():
    warned: set[str] = set()
    assert kind_for("spy", "SOMETHING_NEW", warned=warned) is Kind.UNCHECKABLE
    assert "spy:SOMETHING_NEW" in warned


def test_kind_lookup_is_case_insensitive():
    assert kind_for("nemotron", "FIRST_NAME") is Kind.PERSON_NAME
    assert kind_for("spy", "email") is Kind.EMAIL
