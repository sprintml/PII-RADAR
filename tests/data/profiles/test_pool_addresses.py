"""Reading a pool address into its parts without reshaping the row."""

import pytest

from src.edit_regen.data.profiles.address_parts import (
    UnparseableAddress,
    address_body,
    parse_address,
    split_address,
    street_line,
)
from tests.data.profiles.pool_rows import pool_row


def test_address_body_drops_the_parts_the_row_restates():
    row = pool_row(
        3,
        address="Largo Martins, 112, 59800-000, Martins, Brazil",
        postcode="59800-000",
        city="Martins",
        country="Brazil",
    )
    assert address_body(row) == "Largo Martins, 112"
    # Reading is not rewriting: the row keeps the whole address it states.
    assert row["address"] == "Largo Martins, 112, 59800-000, Martins, Brazil"


def test_address_body_matches_fields_not_commas():
    # The Dutch country name carries a comma, so a positional split would
    # keep the wrong parts.
    row = pool_row(
        4,
        address="Bavel Plein, 167, 4854 AB, Bavel, Netherlands, Kingdom Of The",
        postcode="4854 AB",
        city="Bavel",
        country="Netherlands, Kingdom Of The",
    )
    assert address_body(row) == "Bavel Plein, 167"


def test_address_body_passes_through_an_address_without_the_suffix():
    # `number street`, which is what the mockaroo and generated rows write.
    assert address_body(pool_row(5, address="98 Norway Maple Trail")) == "98 Norway Maple Trail"
    assert address_body(pool_row(7, address=None)) == ""


def test_an_address_with_nothing_left_after_the_suffix_is_left_alone_and_the_parser_refuses_it():
    row = pool_row(6, address=", postcode6, city6, country6")
    assert address_body(row) == row["address"]
    with pytest.raises(UnparseableAddress):
        parse_address(row)


def test_a_digit_initial_street_is_cut_after_the_suffix_not_before():
    """`3 Maja, 115, ...` parses as street `3 Maja`, not building number `3`."""
    row = pool_row(
        8,
        address="3 Maja, 115, 00-001, Warszawa, Poland",
        postcode="00-001",
        city="Warszawa",
        country="Poland",
        region="PL",
    )
    assert split_address(row) == ("115", "3 Maja")
    assert street_line(row) == "3 Maja 115"


@pytest.mark.parametrize("address,expected", [
    ("Lübsstraße, 115", ("115", "Lübsstraße")),
    ("2977 International Junction", ("2977", "International Junction")),
    # The anglophone rows put a secondary unit in front; it belongs to neither
    # part and only `street_line` puts it back.
    ("Flat 12B, 5 High St", ("5", "High St")),
    ("Apt. 4, 5 High St", ("5", "High St")),
    # A street that begins with a digit is not a building number: the comma
    # form is read first.
    ("3 Maja, 115", ("115", "3 Maja")),
    # Numbers as the sources write them.
    ("High St, 12A", ("12A", "High St")),
    ("High St, 12/14", ("12/14", "High St")),
    ("High St, 115-117", ("115-117", "High St")),
])
def test_split_address_reads_every_subsets_own_format(address, expected):
    """`street, number` for the pruned pool rows, `number street` for the rest."""
    assert split_address({"address": address}) == expected


@pytest.mark.parametrize("address", ["", None, "Hauptstrasse", "Flat 12B, High St",
                                     "Some Place, Leeds"])
def test_an_address_that_will_not_cut_is_refused_rather_than_rendered_whole(address):
    with pytest.raises(UnparseableAddress):
        split_address({"address": address})


@pytest.mark.parametrize("address,region,expected", [
    ("Lübsstraße, 115", "DE", "Lübsstraße 115"),
    ("Lübsstraße, 115", "ES", "Lübsstraße, 115"),
    ("Lübsstraße, 115", "GB", "115 Lübsstraße"),
    # A region the table does not name keeps the order its own address was
    # written in, which is all the pool says about it.
    ("Lübsstraße, 115", "CN", "Lübsstraße, 115"),
    ("2977 International Junction", "CN", "2977 International Junction"),
    # The unit comes back in front, so a composed full_address still shows it.
    ("Flat 12B, 5 High St", "GB", "Flat 12B, 5 High St"),
])
def test_street_line_joins_the_parts_the_way_the_region_writes_them(address, region, expected):
    assert street_line({"address": address, "region": region}) == expected


def test_the_unit_of_an_address_is_kept_apart_from_its_parts():
    assert parse_address({"address": "Flat 12B, 5 High St"}).unit == "Flat 12B, "
