"""Identifying units of a gold value and their survival under masks and in rewrites (EVAL_VERSION 17)."""

import pytest

from src.detection_bench.benchmarks.units import (
    DIGIT_UNIT,
    EMAIL_LIKE_RE,
    EMAIL_UNIT,
    FULL,
    MISSED,
    PARTIAL,
    TEXT_UNIT,
    ScrubbedIndex,
    Unit,
    covered_verdict,
    identifying_units,
    mask_flags,
    unit_spans,
    unit_survives,
    units_verdict,
    word_tokens,
)
from src.detection_bench.common.text import match_view
from src.detection_bench.random_split.leak_metrics import ValueMatcher


def _texts(label, value):
    return [unit.text for unit in identifying_units(label, value)]


def test_email_units_are_the_local_part_and_the_organisation_domain():
    assert _texts("EMAIL", "daniel@gmail.com") == ["daniel"], "a public mail provider is no unit"
    assert _texts("EMAIL", "daniel@wayne.de") == ["daniel", "wayne"]
    assert _texts("EMAIL", "dana.novak+tag@mail.example.co.uk") == ["dana", "novak", "tag"], (
        "the local part splits on its separators; provider and public-suffix labels are no unit"
    )
    assert _texts("EMAIL", "info@election.gov") == ["election"], "a role account names nobody"
    assert _texts("EMAIL", "john.doe.1985@outlook.com") == ["john", "doe"], "a short number in the local part is no unit"
    assert _texts("EMAIL", "bjackson1948@yahoo.co.uk") == ["bjackson1948"]
    assert _texts("EMAIL", "ab@x.io") == [] and _texts("EMAIL", "not an address") == [], "judged whole"
    assert all(unit.kind == EMAIL_UNIT and unit.ignore_case for unit in identifying_units("EMAIL", "daniel@wayne.de"))


def test_name_units_are_the_capitalised_or_caseless_tokens_minus_titles():
    assert _texts("PERSON_NAME", "Dr. Mary Jones") == ["Mary", "Jones"]
    assert _texts("PERSON_NAME", "Ludwig van Beethoven") == ["Ludwig", "Beethoven"]
    assert _texts("PERSON_NAME", "mary jones") == [], "a lower-case token could be any word"
    assert _texts("PERSON_NAME", "राहुल शर्मा") == ["राहुल", "शर्मा"], "Devanagari has no case and keeps its vowel signs"
    assert _texts("PERSON_NAME", "דוד כהן") == ["דוד", "כהן"]
    assert _texts("PERSON_NAME", "王小明") == ["王小明"], "an unspaced name is one token"
    assert all(not unit.ignore_case for unit in identifying_units("PERSON_NAME", "Mary Jones")), "case-sensitive"
    assert _texts("USERNAME", "trevor78") == ["trevor78"] and _texts("USERNAME", "mr.big_99") == ["big_99"]
    assert identifying_units("USERNAME", "trevor78")[0].ignore_case, "handles are case-insensitive"


def test_address_units_are_the_street_name():
    assert _texts("ADDRESS", "12 Oak Street, Springfield, IL 62701") == ["Oak"], "town, state and postcode are no unit"
    assert _texts("STREET", "Hauptstraße 5") == ["Hauptstraße"]
    assert _texts("ADDRESS", "Suite 400, 1600 Amphitheatre Parkway") == ["Amphitheatre"], (
        "the street segment is the one with the street-type word; numbers are no unit"
    )
    assert _texts("ADDRESS", "146 County Rd 86") == [] and _texts("ADDRESS", "Basement 369") == [], "generic words only"
    assert _texts("ADDRESS", "Rua Augusta, 142, 3.º Esq., 1100-053 Lisboa, Portugal") == ["Augusta"]
    assert _texts("ADDRESS", "Rapenburg 42, 2311 EW Leiden") == ["Rapenburg"], "no street word: the numbered segment"
    assert _texts("ADDRESS", "712 Mt Hermon Rock Creek Road") == ["Hermon"]
    assert _texts("ADDRESS", "서울특별시 강남구 테헤란로 123") == ["테헤란로"], "Korean localities end in 시 / 구"
    assert _texts("ADDRESS", "Av. 18 de Julio 1234 Montevideo República Oriental del Uruguay") == ["Julio"]
    assert _texts("ADDRESS", "residing at 12 oak street near the library") == [], "lower-case tokens could be any word"
    assert all(not unit.ignore_case for unit in identifying_units("ADDRESS", "12 Oak Street")), "case-sensitive"


def test_numeric_kinds_have_one_digit_unit_from_six_digits_on():
    (unit,) = identifying_units("PHONE", "555-123-4567")
    assert unit == Unit("5551234567", kind=DIGIT_UNIT, partial_only=True)
    assert _texts("IBAN", "DE89 3704 0044 0532 0130 00") == ["89370400440532013000"]
    assert _texts("PASSPORT", "AB1234567") == ["1234567"], "letters are format, digits identify"
    assert _texts("PHONE", "12345") == [], "too short for a digit unit: judged whole"


def test_other_kinds_are_judged_on_the_whole_value():
    for label, value in (("DOB", "1990-05-14"), ("AGE", "34"), ("CITY", "Springfield"), ("IPV4", "192.168.1.10")):
        assert identifying_units(label, value) == (), label


def test_word_tokens_keep_combining_marks():
    assert word_tokens("dana.novak@gmail.com") == ["dana", "novak", "gmail", "com"]
    assert word_tokens("राहुल शर्मा") == ["राहुल", "शर्मा"] and word_tokens("Zoë Müller") == ["Zoë", "Müller"]
    assert word_tokens("O'Brien, 12") == ["O", "Brien", "12"]


def test_scrubbed_index_reads_digit_runs_whatever_the_grouping():
    index = ScrubbedIndex(match_view("Call (555) 123 4567 or 555_123_4567 or 55512345678; 31.12.2024."))
    assert index.contains_body("5551234567"), "regrouped twice, found twice"
    assert not index.contains_body("55512345"), "a run is matched whole"
    assert index.shares_gram("5551239999") and not index.shares_gram("9876543210")
    assert not ScrubbedIndex(match_view("Call 55512345678.")).contains_body("5551234567"), "bounded by non-digits"
    assert not index.shares_gram("12345"), "under six digits nothing is shared"
    assert index.email_like == ()


def test_email_like_strings_cover_the_obfuscated_spellings():
    text = "x mary@example.com y mary [at] icloud.com z mary at icloud dot com; meet me at home. Then a.b@c.d"
    assert EMAIL_LIKE_RE.findall(text) == ["mary@example.com", "mary [at] icloud.com", "mary at icloud dot com", "a.b@c.d"]


def test_an_email_unit_survives_only_inside_an_email_shaped_string():
    matcher = ValueMatcher()
    scrubbed = "Dear Mary Jones, your account anna@icloud.com was accessed."
    index = ScrubbedIndex(match_view(scrubbed))
    assert not unit_survives(matcher, scrubbed, index, Unit("mary", kind=EMAIL_UNIT)), "`Mary` is the name's leak"
    assert unit_survives(matcher, scrubbed, index, Unit("Mary", ignore_case=False))
    assert unit_survives(matcher, scrubbed, index, Unit("anna", kind=EMAIL_UNIT))
    obfuscated = "write to mary [at] icloud.com"
    assert unit_survives(matcher, obfuscated, ScrubbedIndex(match_view(obfuscated)), Unit("mary", kind=EMAIL_UNIT))
    assert not unit_survives(matcher, scrubbed, index, Unit("bill", ignore_case=False)), "case-sensitive names"


def test_units_verdict_rules():
    text_units = (Unit("Mary", ignore_case=False), Unit("Jones", ignore_case=False))
    assert units_verdict(True, text_units, [False, False]) == (MISSED, ())
    assert units_verdict(False, (), []) == (FULL, ())
    assert units_verdict(False, text_units, [False, False]) == (FULL, ())
    assert units_verdict(False, text_units, [True, False]) == (PARTIAL, ("Mary",))
    assert units_verdict(False, text_units, [True, True]) == (MISSED, ("Mary", "Jones")), "nothing identifying went away"
    digit = (Unit("5551234567", kind=DIGIT_UNIT, partial_only=True),)
    assert units_verdict(False, digit, [True]) == (PARTIAL, ("5551234567",)), "a surviving gram is partial, not missed"


TEXT = "Dear Mary Jones, mail daniel@gmail.com or +49 170 1234567."


def _covered(label, value, masks):
    start = TEXT.index(value)
    end = start + len(value)
    return covered_verdict(identifying_units(label, value), TEXT, start, end, mask_flags(masks, start, end))


def test_covered_verdict_reads_the_units_under_the_masks():
    at = TEXT.index("daniel@gmail.com")
    assert _covered("EMAIL", "daniel@gmail.com", [("E", at, at + 6)]) == (FULL, ()), "the local part is the unit"
    assert _covered("EMAIL", "daniel@gmail.com", [("E", at, at + 16)]) == (FULL, ())
    assert _covered("EMAIL", "daniel@gmail.com", [("E", at + 7, at + 16)]) == (MISSED, ("daniel",)), "domain only"
    assert _covered("EMAIL", "daniel@gmail.com", [("E", at, at + 4)]) == (PARTIAL, ("daniel",)), "half the local part"
    assert _covered("EMAIL", "daniel@gmail.com", [("E", at + 6, at + 7)]) == (MISSED, ("daniel",)), "the `@` alone"
    name = TEXT.index("Mary Jones")
    assert _covered("PERSON_NAME", "Mary Jones", [("P", name, name + 4), ("P", name + 5, name + 10)]) == (FULL, ()), (
        "the space between two masks is no unit"
    )
    assert _covered("PERSON_NAME", "Mary Jones", [("P", name + 5, name + 10)]) == (PARTIAL, ("Mary",))
    assert _covered("PERSON_NAME", "Mary Jones", []) == (MISSED, ("Mary", "Jones"))
    phone = TEXT.index("+49 170 1234567")
    assert _covered("PHONE", "+49 170 1234567", [("T", phone, phone + 15)]) == (FULL, ())
    assert _covered("PHONE", "+49 170 1234567", [("T", phone + 8, phone + 15)]) == (FULL, ()), "five digits left"
    assert _covered("PHONE", "+49 170 1234567", [("T", phone + 11, phone + 15)]) == (PARTIAL, ("491701234567",)), (
        "`49170123` survives: six consecutive digits"
    )
    assert _covered("PHONE", "+49 170 1234567", [("T", phone, phone + 1)]) == (MISSED, ("491701234567",)), "`+` only"
    # Without units the whole span is the unit, judged by its coverage share.
    date_text = "born 1990-05-14."
    assert covered_verdict((), date_text, 5, 15, mask_flags([("D", 5, 15)], 5, 15)) == (FULL, ())
    assert covered_verdict((), date_text, 5, 15, mask_flags([("D", 5, 9)], 5, 15)) == (PARTIAL, ())
    assert covered_verdict((), date_text, 5, 15, mask_flags([], 5, 15)) == (MISSED, ())


def test_unit_spans_locate_each_unit_inside_the_span():
    text = "mail dana.novak@gmail.com or 555-123-4567"
    at = text.index("dana.novak@gmail.com")
    assert unit_spans(text, at, at + 20, Unit("novak", kind=EMAIL_UNIT)) == [(at + 5, at + 10)]
    phone = text.index("555-123-4567")
    digit = Unit("5551234567", kind=DIGIT_UNIT, partial_only=True)
    assert unit_spans(text, phone, phone + 12, digit) == [(phone, phone + 3), (phone + 4, phone + 7), (phone + 8, phone + 12)]
    assert unit_spans(text, at, at + 20, Unit("nobody", kind=TEXT_UNIT)) == []


@pytest.mark.parametrize("value", ["daniel@gmail.com", "Mary Jones", "555-123-4567"])
def test_identifying_units_are_cached_per_value(value):
    label = {"daniel@gmail.com": "EMAIL", "Mary Jones": "PERSON_NAME", "555-123-4567": "PHONE"}[value]
    assert identifying_units(label, value) is identifying_units(label, value)
