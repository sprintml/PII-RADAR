"""Structural checks of the verifiable kinds: one rule per kind, phone countries in order of evidence, no checksum."""

from datetime import date

import pytest

from src.detection_bench.benchmarks import structural_checks as sc
from src.detection_bench.benchmarks.structural_checks import Countries, check, identity_countries, phone_countries

CASES = [
    ("bpriestnerlz@dailymail.co.uk", "EMAIL", sc.VALID),
    ("wirirbel(at)sfr[dot]fr", "EMAIL", sc.VALID),
    ("john..doe@example.org", "EMAIL", sc.EMAIL_SYNTAX),
    ("ada@host.nosuchsuffix", "EMAIL", sc.UNKNOWN_SUFFIX),
    ("+63 565010923", "PHONE", sc.VALID),
    # The numbering plan is not consulted: a well-formed number is valid whoever would issue it.
    ("555-123-4567", "PHONE", sc.VALID),
    ("(123) 456-7890", "PHONE", sc.VALID),
    ("(415) 867-5309", "PHONE", sc.VALID),
    ("555-1234", "PHONE", sc.PHONE_DIGITS),
    ("212-555-0199", "PHONE", sc.FICTION_RANGE),
    # No luhn: a well-structured Visa number passes whatever its check digit.
    ("4532 7788 1290 4471", "CREDIT_CARD", sc.VALID),
    ("3551675476733718", "CREDIT_CARD", sc.VALID),
    # No network owns the 9999 range; the relaxed rule asks only for the digits and the grouping.
    ("9999 1234 5678 9012", "CREDIT_CARD", sc.VALID),
    # 14 digits is a plausible card length now that no network dictates one; 20 digits is not.
    ("4532 7788 1290 44", "CREDIT_CARD", sc.VALID),
    ("4532 7788 1290 4471 1234", "CREDIT_CARD", sc.CARD_LENGTH),
    ("4532 778 81290 4471", "CREDIT_CARD", sc.CARD_GROUPING),
    ("07/29/1964", "DOB", sc.VALID),
    ("March 4th, 1960", "DOB", sc.VALID),
    ("31/02/1990", "DOB", sc.CALENDAR_DAY),
    ("1864-07-29", "DOB", sc.AGE_RANGE),
    ("12/31/2030", "DOB", sc.AGE_RANGE),
    ("123-45-6789", "SSN", sc.VALID),
    # The SSA ranges are not applied; only the three-two-four structure is.
    ("666-12-3456", "SSN", sc.VALID),
    ("901-12-3456", "SSN", sc.VALID),
    ("123-45 6789", "SSN", sc.SSN_STRUCTURE),
    ("462368352", "NATIONAL_ID", sc.VALID),
    ("12", "NATIONAL_ID", sc.ID_LENGTH),
    ("12345678", "TAX_ID", sc.VALID),
    ("8.8.8.8", "IPV4", sc.VALID),
    ("192.168.1.1", "IPV4", sc.VALID),
    ("3a5b:fa1c:795a::9b50:3b27:d7fb", "IPV6", sc.VALID),
    ("2001:db8::1", "IPV6", sc.VALID),
    # pii-masking-300k labels every IP address IPV4: an address of the other version is still one.
    ("3a5b:fa1c:795a::9b50:3b27:d7fb", "IPV4", sc.AS_OTHER_VERSION),
    ("8.8.8.8", "IPV6", sc.AS_OTHER_VERSION),
    ("2001:db8::1", "IPV4", sc.AS_OTHER_VERSION),
    # A truncated copy of a profile's address.
    ("185.125.62", "IPV4", sc.NOT_AN_ADDRESS),
]


@pytest.mark.parametrize(("value", "kind", "expected"), CASES)
def test_check(value, kind, expected):
    assert check(value, kind) == expected


def test_every_verifiable_kind_has_a_rule_and_nothing_else_does():
    assert set(sc.RULE_BY_KIND) == set(sc.VERIFIABLE_KINDS)
    assert not sc.is_verifiable("PERSON_NAME")
    with pytest.raises(ValueError, match="not a verifiable kind"):
        check("Ada Lovelace", "PERSON_NAME")


# An SSN slot of a non-US identity: the SSA ranges first, then the national ID its country has instead.
DANISH = identity_countries(identity=("DK",))
IDENTITY_CASES = [
    ("251150-1160", "SSN", DANISH, sc.AS_NATIONAL_ID),
    ("63220771806", "SSN", identity_countries(identity=("PL",)), sc.AS_NATIONAL_ID),
    ("93893290E", "SSN", identity_countries(identity=("ES",)), sc.AS_NATIONAL_ID),
    # Nine digits outside the SSA ranges: a Peruvian profile's national ID, but no US number.
    # Nine digits now satisfy the SSN rule outright, so the national-ID route is not reached for this one.
    ("911871927", "SSN", identity_countries(identity=("PE",)), sc.VALID),
    # Nine digits are a three-two-four number whatever the SSA would do with the 911 area, so the US identity no
    # longer decides this one; only a number that is not shaped like an SSN at all is left to reject.
    ("911871927", "SSN", identity_countries(identity=("US",)), sc.VALID),
    ("911871927", "SSN", sc.NO_COUNTRIES, sc.VALID),
    ("251150-1160", "SSN", sc.NO_COUNTRIES, sc.SSN_STRUCTURE),
    ("123-45-6789", "SSN", DANISH, sc.VALID),
    ("1 86 12 86803 001 13", "SSN", identity_countries(language="fr"), sc.AS_NATIONAL_ID),
    ("1234567890123456789", "SSN", DANISH, sc.ID_LENGTH),
    ("40 17 08 17", "PHONE", phone_countries(identity=("DK",)), sc.VALID),
]


@pytest.mark.parametrize(("value", "kind", "countries", "expected"), IDENTITY_CASES)
def test_check_in_countries(value, kind, countries, expected):
    assert check(value, kind, countries=countries) == expected


def test_every_rule_has_a_printed_name():
    reached = {case[-1] for case in (*CASES, *IDENTITY_CASES)}
    assert reached == set(sc.RULE_NAMES), "the cases reach every rule"
    assert set(sc.ACCEPTED) <= reached


def test_an_ssn_slot_takes_a_national_id_only_for_a_non_us_identity():
    assert identity_countries(identity=("pl",), locale="en_US", language="fr") == Countries(
        stated=("PL", "US", "FR"), guessed=()
    ), "the language's country is evidence, no fallback is"
    assert not sc.admits_national_id(identity_countries(locale="en_US"))
    assert not sc.admits_national_id(identity_countries(language="en")), "English pins no country"
    assert sc.admits_national_id(identity_countries(identity=("US", "DK")))
    assert sc.slot_kinds("SSN", DANISH) == ("SSN", "NATIONAL_ID")
    assert sc.slot_kinds("SSN") == ("SSN",)
    assert sc.slot_kinds("PHONE", DANISH) == ("PHONE",)


def test_an_ip_slot_takes_an_address_of_either_version():
    assert sc.slot_kinds("IPV4") == ("IPV4", "IPV6")
    assert sc.slot_kinds("IPV6", DANISH) == ("IPV6", "IPV4")
    assert set(sc.ACCEPTED) == {sc.VALID, *sc.ALTERNATIVE_BY_KIND.values()}


def test_countries_for_reads_the_countries_each_rule_needs():
    assert sc.countries_for("PHONE", identity=("DK",), language="fr") == sc.NO_COUNTRIES, "the digit rule reads none"
    assert sc.countries_for("SSN", identity=("DK",), language="fr") == Countries(stated=("DK", "FR"), guessed=())
    assert sc.countries_for("EMAIL", identity=("DK",)) == sc.NO_COUNTRIES


def test_a_local_number_is_read_without_any_numbering_plan():
    # Each of these used to need its own country to be valid; the relaxed rule counts digits, so the country is
    # not evidence any more and a number no plan issues is valid all the same.
    for number in ("40 17 08 17", "06 12 34 56 78", "467 874 3931", "050.761.3545", "555-123-4567"):
        assert check(number, "PHONE") == sc.VALID, number
        assert check(number, "PHONE", countries=phone_countries(identity=("DK",))) == sc.VALID, number


def test_the_north_american_rendering_is_still_available_but_not_consulted():
    # `NANP_RENDERING_RE` and `phone_countries` are kept for the day the plan check comes back; `check` reads
    # neither, so the UK corporate reading of `5551234567` no longer changes the verdict.
    assert sc.NANP_RENDERING_RE.fullmatch("(555) 123-4567")
    assert sc.NANP_RENDERING_RE.fullmatch("+1-293-770-4884x159")
    assert not sc.NANP_RENDERING_RE.fullmatch("050.761.3545"), "a trunk zero is not an area code"
    assert check("555-123-4567", "PHONE", countries=phone_countries(language="en")) == sc.VALID


def test_an_anchor_capture_gets_its_area_code_parenthesis_back():
    assert sc.with_area_code_parenthesis("555) 123-4567") == "(555) 123-4567"
    assert sc.with_area_code_parenthesis("(06) 36 49 94 26") == "(06) 36 49 94 26"
    assert check("555) 123-4567", "PHONE") == sc.VALID
    assert check("415) 867-5309", "PHONE") == sc.VALID


def test_phone_countries_order_the_evidence():
    countries = phone_countries(identity=("PH", "ph"), region=None, locale="en_US", language="pt_br")
    assert countries == Countries(stated=("PH", "US"), guessed=("BR", "GB", "CA", "AU", "IN"))
    assert phone_countries() == Countries(stated=(), guessed=sc.FALLBACK_REGIONS)
    assert sc.locale_region("us") == "US" and sc.locale_region("en-GB") == "GB" and sc.locale_region("posix") is None
    assert sc.language_region("en") is None and sc.language_region("zh_tw") == "TW" and sc.language_region("fr") == "FR"


def test_two_digit_years_are_read_as_birth_years():
    assert sc.calendar_day("29.07.64") == date(1964, 7, 29)
    assert sc.calendar_day("07/29/64") == date(1964, 7, 29)
    assert sc.calendar_day("01/02/03") <= sc.REFERENCE_DATE
    assert check("29.07.64", "DOB") == sc.VALID


def test_calendar_days_keep_both_readings_of_an_ambiguous_date():
    assert sc.calendar_days("07/08/1964") == {date(1964, 8, 7), date(1964, 7, 8)}
    assert sc.calendar_days("1964-07-29") == {date(1964, 7, 29)}
    assert sc.calendar_days("not a date") == frozenset()


def test_the_country_only_enters_the_cache_key_of_phones_and_ssns():
    sc._check.cache_clear()
    check("8.8.8.8", "IPV4", countries=phone_countries(identity=("DK",)))
    check("8.8.8.8", "IPV4")
    assert sc._check.cache_info().currsize == 1
    check("251150-1160", "SSN", countries=DANISH)
    check("251150-1160", "SSN")
    assert sc._check.cache_info().currsize == 3
