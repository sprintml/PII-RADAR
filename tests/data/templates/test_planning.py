"""Planning a template: which placeholders become edit slots, and for which persona."""

import pytest

from src.edit_regen.data.templates.planning import (
    UnownedSlot,
    mapped_field,
    plan_template,
    required_fields,
)
from tests.data.templates.builders import kept, span


def _date_span(template):
    start = template.index("<DATE>")
    return dict(start=start, end=start + 6, type="DATE", value="1/2/1980", persona=1)


def test_every_mapped_placeholder_is_an_edit_whoever_it_belongs_to():
    """Personas are not told apart: only unmapped types return to their value."""
    template = "Patient <FULL_NAME> saw Dr <FULL_NAME> at <TIME>."
    spans = [span(8, 19, "FULL_NAME", "Ann Lee", 1),
             span(27, 38, "FULL_NAME", "Bob Roy", 2),
             span(42, 48, "TIME", "14:05", 1)]
    text, slots, counts = plan_template(template, spans, [])

    assert [slot.pii_type for slot in slots] == ["name", "name"]
    assert [slot.original for slot in slots] == ["Ann Lee", "Bob Roy"]
    assert counts["unmapped_TIME"] == 1
    assert text[slots[0].start:slots[0].end] == "<FULL_NAME>"
    assert text.endswith("at 14:05.")


def test_birth_cue_turns_a_date_into_a_date_of_birth():
    labeled = "Date of Birth: <DATE>"
    plain = "Appointment on <DATE>"
    date = _date_span(labeled)
    assert mapped_field(date, labeled) == "date_of_birth"
    assert mapped_field(date, plain) is None


@pytest.mark.parametrize("language,label", [
    ("de", "Geburtsdatum: "), ("es", "Fecha de nacimiento: "), ("pl", "Data urodzenia: "),
    ("ja", "生年月日: "), ("el", "Ημερομηνία γέννησης: "), ("vi", "Ngày sinh: "),
])
def test_the_birth_cue_reads_the_documents_own_language(language, label):
    template = f"{label}<DATE>"
    date = _date_span(template)
    assert mapped_field(date, template, language) == "date_of_birth"
    # A row with no language tries every vocabulary at once, so it fires too.
    assert mapped_field(date, template, None) == "date_of_birth"
    # An unrelated language's stems do not.
    assert mapped_field(date, template, "en") is None


@pytest.mark.parametrize("template", ["<DATE> (date of birth)", "<birth_date>\n  <DATE>"],
                         ids=["after_the_date", "line_above_a_bare_value"])
def test_the_birth_cue_reads_after_the_date_and_the_line_above_a_bare_value(template):
    assert mapped_field(_date_span(template), template, "en") == "date_of_birth"


def test_a_building_number_and_a_street_are_two_slots_of_their_own():
    template = "<ADDRESS_BUILDINGNUM> <ADDRESS_STREET>"
    spans = [span(0, 21, "ADDRESS_BUILDINGNUM", "12"), span(22, 38, "ADDRESS_STREET", "High St")]
    _, slots, _ = plan_template(template, spans, [])
    assert [slot.pii_type for slot in slots] == ["building_number", "street"]
    assert required_fields("street") == ("address",)
    assert required_fields("building_number") == ("address",)


def test_a_bare_place_name_annotated_as_an_address_is_planned_as_a_city():
    _, slots, counts = plan_template("Lives in <ADDRESS>.", [span(9, 18, "ADDRESS", "Manitowish")], [])
    assert [slot.pii_type for slot in slots] == ["city"]
    assert counts["address_subpart_as_city"] == 1


def test_an_address_with_a_digit_stays_a_whole_address():
    _, slots, _ = plan_template("Lives in <ADDRESS>.", [span(9, 18, "ADDRESS", "5 High St")], [])
    assert [slot.pii_type for slot in slots] == ["full_address"]


def test_kept_age_and_sex_become_slots():
    template = "Age: 46, Sex: F"
    _, slots, _ = plan_template(template, [], [kept(5, 7, "AGE", "46"), kept(14, 15, "SEX", "F")])
    assert [slot.pii_type for slot in slots] == ["age", "sex"]


def test_a_kept_item_the_schema_has_no_field_for_is_copy_supervision():
    _, slots, _ = plan_template("Age: 46, Sex: F", [], [kept(0, 3, "TIME", "14:05")])
    assert slots == []


@pytest.mark.parametrize("label", ["IP_ADDRESS", "IPV4"])
def test_each_corpus_spells_the_ip_label_its_own_way_and_both_are_the_one_field(label):
    _, slots, _ = plan_template("IP: 10.0.0.1", [], [kept(4, 12, label, "10.0.0.1")])
    assert [slot.pii_type for slot in slots] == ["ip_address"]


def test_order_personas_are_read_only_when_asked_and_an_unowned_slot_is_refused():
    template = "<FULL_NAME> wrote to <FULL_NAME> on <DATE>."
    spans = [span(0, 11, "FULL_NAME", "Ann Lee", 1), span(21, 32, "FULL_NAME", "Bob Roy", 2),
             span(36, 42, "DATE", "1/2/2020", 0)]
    _, folded, _ = plan_template(template, spans, [])
    assert [slot.persona for slot in folded] == [1, 1]
    _, slots, counts = plan_template(template, spans, [], personas=True)
    assert [slot.persona for slot in slots] == [1, 2]
    # An event date is persona 0 and filled, never a slot.
    assert counts["unmapped_DATE"] == 1
    with pytest.raises(UnownedSlot):
        plan_template(template, [span(0, 11, "FULL_NAME", "Ann Lee", 0)], [], personas=True)
