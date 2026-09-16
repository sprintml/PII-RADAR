"""Value formats: what a template is, and when one value's shape fits another.

The build transfers a format only when it can do it exactly, so most of these
cases are about refusing: a stream of the wrong length, a date that is not a
date, a field whose shape is its content.
"""

import pytest

from src.edit_regen.data.formats import (
    DAY_FIRST_ANGLOPHONE_REGIONS,
    FORMAT_TRANSFER_FIELDS,
    ValueOrigin,
    character_classes,
    parse_date,
    refill_runs,
    render_date,
    transfer_format,
    value_origin,
    value_template,
)

PROFILES = ValueOrigin("profiles", "BR")
MOCKAROO = ValueOrigin("mockaroo_profiles", "US")
BRITISH = ValueOrigin("anglophone_profiles", "GB")
AMERICAN = ValueOrigin("anglophone_profiles", "US")


def test_the_evaluation_inventory_templates_values_with_this_implementation():
    """One templating rule, or a mined inventory would not describe a built cache."""
    from src.edit_regen.evaluation.profile_reconstruction import formats as evaluation

    assert evaluation.value_template is value_template
    assert evaluation.value_template("4895-3700-3279-2142") == "D4-D4-D4-D4"
    assert evaluation.MAXIMUM_TEMPLATED_LENGTH == 128


@pytest.mark.parametrize("value, classes", [
    ("4895-3700-3279-2142", "D" * 16),
    ("P1234567", "AD" + "D" * 6),
    ("(555) 123-4567", "D" * 10),
    ("", ""),
])
def test_character_classes_drop_everything_a_refill_rewrites(value, classes):
    assert character_classes(value) == classes


@pytest.mark.parametrize("source, target, refilled", [
    # The card's grouping is the source's; its digits are the target's.
    ("4895-3700-3279-2142", "5105105105105100", "5105-1051-0510-5100"),
    ("4895 3700 3279 2142", "5105105105105100", "5105 1051 0510 5100"),
    ("634-479-83000", "46046080169", "460-460-80169"),
    # Case follows the source position, so a lowercase pool passport still
    # renders as the document's uppercase one.
    ("P123456", "b234567", "B234567"),
    ("ab-1234", "CD-9876", "cd-9876"),
    ("(555) 123-4567", "5559998888", "(555) 999-8888"),
    # Different stream lengths, or a letter where the source has a digit,
    # cannot be refilled without inventing or dropping content.
    ("1" * 15, "2" * 16, None),
    ("(555) 123-4567", "+1 555 999 8888", None),
    ("12345678", "A2345678", None),
    ("12345678", "", None),
])
def test_refill_runs_moves_shape_and_never_content(source, target, refilled):
    assert refill_runs(source, target) == refilled


@pytest.mark.parametrize("value, origin, parsed", [
    # `profiles` writes the ambiguous slashed date both ways: month-first is
    # tried first, and a value that cannot be read that way falls to day-first.
    ("07/06/1957", PROFILES, (6, 7, 1957)),
    ("25/03/1957", PROFILES, (25, 3, 1957)),
    ("07/06/1957", MOCKAROO, (6, 7, 1957)),
    ("5/7/1980", MOCKAROO, (7, 5, 1980)),
    # The generated subset states its convention by region.
    ("07/06/1957", BRITISH, (7, 6, 1957)),
    ("07/06/1957", AMERICAN, (6, 7, 1957)),
    # Dashed and dotted are day-first, `D4`-first is ISO, whatever the subset.
    ("17-05-1992", MOCKAROO, (17, 5, 1992)),
    ("17.05.1992", MOCKAROO, (17, 5, 1992)),
    ("1992-05-17", MOCKAROO, (17, 5, 1992)),
    ("17 May 1992", PROFILES, (17, 5, 1992)),
    ("17 Mar 1992", PROFILES, (17, 3, 1992)),
    ("May 17, 1992", PROFILES, (17, 5, 1992)),
    # Not a date this module reads, or not a date at all.
    ("31/02/1990", PROFILES, None),
    ("07/06/57", PROFILES, None),
    ("17 Maifest 1992", PROFILES, None),
    ("hello", PROFILES, None),
])
def test_parse_date_reads_a_value_under_its_own_convention(value, origin, parsed):
    assert parse_date(value, origin) == parsed


@pytest.mark.parametrize("like, origin, rendered", [
    ("07/06/1957", PROFILES, "11/03/1975"),
    ("07/06/1957", BRITISH, "03/11/1975"),
    ("5/7/1980", MOCKAROO, "11/3/1975"),
    ("17-05-1992", PROFILES, "03-11-1975"),
    ("1992-05-17", PROFILES, "1975-11-03"),
    ("17 Mar 1992", PROFILES, "03 Nov 1975"),
    ("17 March 1992", PROFILES, "03 November 1975"),
    ("MARCH 17, 1992", PROFILES, "NOVEMBER 03, 1975"),
    ("hello", PROFILES, None),
])
def test_render_date_writes_a_date_in_another_value_s_layout(like, origin, rendered):
    assert render_date(3, 11, 1975, like=like, origin=origin) == rendered


def test_transfer_format_writes_the_target_value_in_the_source_s_format():
    # A date crosses subsets and spellings; only its layout is the source's.
    assert transfer_format("date_of_birth", "07/06/1957", "17 May 1992",
                           source_origin=PROFILES, target_origin=PROFILES) == ("05/17/1992", True)
    assert transfer_format("date_of_birth", "17 Mar 1957", "1992-05-17",
                           source_origin=PROFILES, target_origin=PROFILES) == ("17 May 1992", True)
    # Two values that already share a layout transfer trivially.
    assert transfer_format("national_id", "123-456-789", "987-654-321") == ("987-654-321", True)
    # An unreadable date, an incompatible stream, and a field whose shape is
    # its content are all left exactly as the target profile states them.
    assert transfer_format("date_of_birth", "07/06/1957", "sometime in 1992",
                           source_origin=PROFILES, target_origin=PROFILES) == \
        ("sometime in 1992", False)
    assert transfer_format("postcode", "LS1 1AA", "46425-000") == ("46425-000", False)
    assert transfer_format("email", "ann@x.org", "bob@y.org") == ("bob@y.org", False)
    assert transfer_format("city", "Leeds", "Hull") == ("Hull", False)
    assert transfer_format("passport", "", "P1234567") == ("P1234567", False)


def test_transfer_format_is_deterministic_and_touches_only_listed_fields():
    for field in ("name", "city", "country", "email", "address", "age", "sex", "ip_address"):
        assert field not in FORMAT_TRANSFER_FIELDS
    first = transfer_format("phone_number", "(555) 123-4567", "5559998888")
    assert first == transfer_format("phone_number", "(555) 123-4567", "5559998888")
    assert first == ("(555) 999-8888", True)


def test_value_origin_reads_the_subset_off_the_pool_identity():
    origin = value_origin("anglophone_profiles:ang_00000001", {"region": "gb"})
    assert origin == ValueOrigin("anglophone_profiles", "GB")
    assert value_origin("profiles:pr_1", {}) == ValueOrigin("profiles", "")


def test_day_first_regions_agree_with_the_generated_subset():
    """The table here and the generator there must state the same convention."""
    from src.edit_regen.data.profiles.synthesis import ANGLOPHONE_LOCALES

    assert DAY_FIRST_ANGLOPHONE_REGIONS == frozenset(
        locale.region for locale in ANGLOPHONE_LOCALES if locale.day_first
    )
