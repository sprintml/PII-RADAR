"""Addresses, states and countries a template writes: shapes, layout groups, short forms."""

import random

from src.edit_regen.data.templates.addresses import (
    ADDRESS_SHAPES,
    address_groups,
    address_shape,
    address_shapes,
    compose_address,
    country_value,
    has_short_country,
    state_value,
)
from src.edit_regen.data.templates.planning import Slot
from src.edit_regen.data.templates.values import slot_value
from tests.data.templates.builders import BR_PROFILE


def test_the_profile_keeps_its_whole_address_and_the_template_cuts_the_parts():
    """The pool's address is left alone; the shape decides what reaches the text."""
    assert BR_PROFILE["address"].endswith("46425-000, Lagoa Real, Brazil")
    assert slot_value(BR_PROFILE, Slot(0, 1, "street", "High St")) == "Alameda Lagoa Real"
    assert slot_value(BR_PROFILE, Slot(0, 1, "building_number", "12")) == "217"
    assert compose_address(BR_PROFILE, "{street_line}") == "217 Alameda Lagoa Real"
    assert compose_address(BR_PROFILE, "{street} {building_number}") == "Alameda Lagoa Real 217"
    assert (compose_address(BR_PROFILE, "{street_line}, {postcode}, {city}, {country}")
            == "217 Alameda Lagoa Real, 46425-000, Lagoa Real, Brazil")
    # An `<ADDRESS_STREET>` whose original carried a number keeps that shape.
    assert slot_value(BR_PROFILE, Slot(0, 1, "street", "12 High St")) == "217 Alameda Lagoa Real"


def test_a_state_is_written_short_only_when_the_document_says_so():
    assert state_value(BR_PROFILE, shorten=False) == "Bahia"
    assert state_value(BR_PROFILE, shorten=True) == "BA"
    assert compose_address(BR_PROFILE, "{street_line}, {city}, {state} {postcode}",
                           shorten_state=True).endswith("Lagoa Real, BA 46425-000")


def test_a_state_with_no_short_form_is_written_in_full_whatever_the_draw_said():
    unknown = {**BR_PROFILE, "state": "Nowhere Land"}
    assert state_value(unknown, shorten=True) == "Nowhere Land"


def test_a_country_is_written_as_its_code_only_when_the_document_says_so():
    """The code is the row's own `region`, so nothing here can contradict it."""
    assert country_value(BR_PROFILE, shorten=False) == "Brazil"
    assert country_value(BR_PROFILE, shorten=True) == "BR"
    assert has_short_country(BR_PROFILE)
    assert compose_address(BR_PROFILE, "{street_line}, {postcode}, {city}, {country}",
                           shorten_country=True).endswith("Lagoa Real, BR")
    assert slot_value(BR_PROFILE, Slot(0, 1, "country", "Spain"), shorten_country=True) == "BR"


def test_a_country_already_written_as_its_code_has_no_shorter_form_to_draw():
    """A document holding it never counts as one that could have shortened."""
    already = {**BR_PROFILE, "country": "BR"}
    assert not has_short_country(already)
    assert country_value(already, shorten=True) == "BR"


def test_a_region_that_is_not_a_country_code_has_no_short_country():
    assert not has_short_country({**BR_PROFILE, "region": ""})


def test_address_shape_is_drawn_once_and_shared_by_both_profiles():
    slots = [Slot(0, 5, "full_address", "12 High St")]
    other = {**BR_PROFILE, "profile_id": "pr_0002", "city": "Salvador",
             "address": "Rua Nova, 9, 40000-000, Salvador, Brazil",
             "postcode": "40000-000"}
    shapes = address_shapes(random.Random(7), slots, BR_PROFILE, other)
    assert shapes[0] in dict(ADDRESS_SHAPES)
    assert address_shapes(random.Random(7), slots, BR_PROFILE, other) == shapes


def test_one_shape_is_drawn_per_annotated_address_not_per_slot():
    """Privasis annotates one address in several surface variants."""
    slots = [Slot(0, 5, "full_address", "12 High St"),
             Slot(6, 11, "full_address", "12 High St, Apt 4, Leeds"),
             Slot(12, 17, "full_address", "9 Other Rd"),
             Slot(18, 23, "city", "Leeds")]
    groups = address_groups(slots)
    assert groups[0] == groups[1] and groups[2] not in (groups[0], None) and groups[3] is None
    shapes = address_shapes(random.Random(3), slots, BR_PROFILE)
    assert shapes[0] == shapes[1] and shapes[3] is None


def test_two_persons_addresses_never_share_a_layout_group():
    slots = [Slot(0, 5, "full_address", "12 High St", 1),
             Slot(6, 11, "full_address", "12 High St, Leeds", 2),
             Slot(12, 17, "full_address", "12 High St, Leeds", 2)]
    groups = address_groups(slots)
    assert groups[0] != groups[1] and groups[1] == groups[2]


def test_address_shapes_are_weighted_towards_the_bare_street():
    rng = random.Random(11)
    drawn = [address_shape(rng, BR_PROFILE) for _ in range(2000)]
    assert drawn.count("{street_line}") > drawn.count("{street_line}\n{postcode} {city}")

