"""Render-time rewrites of a pool row: the chain, postcode forms, streets and cities.

These rewrite what a sample is rendered from, never the pool parquet. The
street, postcode and IP rewrites are the template build's alone, so the paired
10M cache's own normalizer contract has to stay exactly where it was for those;
the city resample is the one that belongs to both chains.
"""

import collections
import ipaddress

import pytest

from src.edit_regen.data.profiles.synthesis import (
    CITY_RESAMPLE_NORMALIZER,
    ROW_NORMALIZERS,
    row_normalizer_name,
)
from src.edit_regen.data.profiles.synthesis import (
    ALPHANUMERIC_POSTCODE_SHARE,
    CITY_RESAMPLE_SHARE,
    POSTCODE_FORMAT_NORMALIZER,
    RENDER_CHAIN_TAIL,
    STREET_LOCALES,
    STREET_RESAMPLE_NORMALIZER,
    load_gazetteer,
    mix_profile_postcode_format,
    render_row_normalizer,
    resample_profile_city,
    resample_profile_street,
)
from tests.data.profiles.pool_rows import BRAZIL_ADDRESS, brazil_row
from tests.support.markers import needs_gazetteer

ADDRESS_TAIL = ", 217, 46425-000, Lagoa Real, Brazil"


def test_the_pool_cache_chain_is_the_city_resample_and_nothing_else():
    """What a subset's pool cache records; renaming it refuses that cache.

    Every subset records the same one rewrite: the address is no longer
    reshaped, so a cached profile states whatever the pool stated.
    """
    for subset in ("profiles", "mockaroo_profiles", "anglophone_profiles"):
        assert row_normalizer_name(subset) == CITY_RESAMPLE_NORMALIZER


def test_the_render_chain_adds_the_street_postcode_and_ip_rewrites_the_cache_does_not_name():
    """Naming them in the pool cache would refuse the 10M paired cache for a
    change the pool cache never made.
    """
    name, normalize = render_row_normalizer("profiles")
    assert name == (f"{STREET_RESAMPLE_NORMALIZER}+{CITY_RESAMPLE_NORMALIZER}"
                    f"+{RENDER_CHAIN_TAIL}")
    assert normalize is not ROW_NORMALIZERS["profiles"][1]


@pytest.mark.parametrize("subset", ["mockaroo_profiles", "anglophone_profiles"])
def test_every_subset_mixes_ip_versions_whether_or_not_it_has_another_rewrite(subset):
    """A subset left out of the chain would render IPv4 only for its rows."""
    name, normalize = render_row_normalizer(subset)
    assert name == f"{CITY_RESAMPLE_NORMALIZER}+{RENDER_CHAIN_TAIL}"
    assert normalize is not None


@needs_gazetteer
def test_the_profiles_chain_redraws_street_and_city_and_keeps_the_pools_address_shape():
    _, normalize = render_row_normalizer("profiles")
    rendered = normalize(brazil_row(ip_address="8.8.4.4"))
    assert rendered["address"].count(",") == 4
    # The postcode may have been rewritten by the same chain, so the tail is
    # checked against what the row ended up stating rather than against the
    # pool's own value.
    assert f", 217, {rendered['postcode']}, Lagoa Real, Brazil" in rendered["address"]
    assert not rendered["address"].startswith("Alameda Lagoa Real")
    assert ipaddress.ip_address(rendered["ip_address"])


def test_a_quarter_of_the_postcodes_are_rewritten_with_letters_in():
    """The gate saw 99% digits in the slot and 47% letters in the benchmark."""
    rows = [brazil_row(profile_id=f"profiles:{index}") for index in range(4_000)]
    mixed = [mix_profile_postcode_format(row) for row in rows]
    lettered = [row for row in mixed if any(c.isalpha() for c in row["postcode"])]
    assert len(lettered) == pytest.approx(ALPHANUMERIC_POSTCODE_SHARE * len(rows), rel=0.1)
    # A rewritten row states the one postcode everywhere, so the text profile
    # and the document never disagree about it.
    for row in lettered:
        assert row["postcode"] in row["address"]
        assert "46425-000" not in row["address"]
    # The rest are passed through untouched, value and address alike.
    untouched = [(row, out) for row, out in zip(rows, mixed) if out not in lettered]
    assert len(untouched) == len(rows) - len(lettered)
    assert all(out == row for row, out in untouched)
    # Stable per profile: the same row is rewritten the same way every time.
    assert mix_profile_postcode_format(rows[0]) == mixed[0]
    assert POSTCODE_FORMAT_NORMALIZER in RENDER_CHAIN_TAIL


def test_a_row_stating_no_postcode_is_passed_through():
    row = brazil_row(postcode="")
    assert mix_profile_postcode_format(row) == dict(row)


def test_the_street_is_redrawn_and_everything_after_it_kept():
    row = brazil_row()
    resampled = resample_profile_street(row)
    assert resampled["address"].endswith(ADDRESS_TAIL)
    assert not resampled["address"].startswith("Alameda Lagoa Real")
    # Nothing else moves: the city, postcode and country still say where it is.
    assert {key: value for key, value in resampled.items() if key != "address"} == \
        {key: value for key, value in row.items() if key != "address"}


def test_a_street_is_stable_for_one_profile_and_differs_between_profiles():
    first = resample_profile_street(brazil_row())["address"]
    assert first == resample_profile_street(brazil_row())["address"]
    others = {resample_profile_street(brazil_row(profile_id=f"br_{index:04d}"))["address"]
              for index in range(1, 40)}
    assert first not in others or len(others) > 30


def test_every_region_of_the_subset_has_a_street_lexicon():
    drawn = {
        region: resample_profile_street(brazil_row(region=region, profile_id=f"{region}_1"))["address"]
        for region in STREET_LOCALES
    }
    assert all(address.endswith(ADDRESS_TAIL) for address in drawn.values())
    assert len(set(drawn.values())) == len(STREET_LOCALES)


@pytest.mark.parametrize("overrides,expected", [
    # Mockaroo addresses are `number street` and are never resampled.
    (dict(address="2977 International Junction"), "2977 International Junction"),
    # A region with no lexicon keeps whatever it had.
    (dict(region="ZZ"), BRAZIL_ADDRESS),
    (dict(address=None), None),
], ids=["number_street", "region_without_a_lexicon", "no_address"])
def test_an_address_off_the_template_is_passed_through(overrides, expected):
    assert resample_profile_street(brazil_row(**overrides))["address"] == expected


def test_a_street_resample_needs_a_profile_id_to_be_stable():
    with pytest.raises(ValueError, match="profile_id"):
        resample_profile_street({"region": "BR", "address": BRAZIL_ADDRESS,
                                 "postcode": "46425-000", "city": "Lagoa Real",
                                 "country": "Brazil"})


@needs_gazetteer
def test_cities_are_redrawn_from_the_rows_own_country_by_population():
    gazetteer = load_gazetteer()
    drawn = collections.Counter(
        resample_profile_city(brazil_row(profile_id=f"br_{index:05d}"))["city"]
        for index in range(8_000)
    )
    kept = drawn.pop("Lagoa Real")
    assert 1 - kept / 8_000 == pytest.approx(CITY_RESAMPLE_SHARE, abs=0.03)
    # Every redrawn city is a real Brazilian one, and the big ones come up more
    # often than the small ones without crowding them out.
    assert set(drawn) <= set(gazetteer["BR"][0])
    assert drawn["São Paulo"] > drawn.most_common()[-1][1]
    assert len(drawn) > 200


def _first_brazil_row(redrawn):
    """The first Brazilian row whose city the resample does (or does not) redraw."""
    for index in range(1_000):
        row = brazil_row(profile_id=f"br_{index:05d}")
        resampled = resample_profile_city(row)
        if (resampled["city"] != row["city"]) == redrawn:
            return row, resampled
    raise AssertionError(f"no row in 1000 with redrawn={redrawn}")


@needs_gazetteer
def test_a_profiles_city_is_stable_and_replaces_the_city_inside_its_address():
    """Otherwise a pool cache built without the street resample states two cities."""
    row, resampled = _first_brazil_row(redrawn=True)
    assert resampled == resample_profile_city(dict(row))
    # Every mention moves together: the street's stem and the restated tail.
    assert resampled["address"] == (
        f"Alameda {resampled['city']}, 217, 46425-000, {resampled['city']}, Brazil")
    # The render-time chain resamples the street first, so there is nothing of
    # the old city left in the address by the time this runs.
    faked = resample_profile_city({**row, "address": "Rua Silva, 217"})
    assert faked["city"] == resampled["city"]
    assert faked["address"] == "Rua Silva, 217"


@needs_gazetteer
def test_a_profile_whose_city_is_kept_keeps_its_address():
    row, resampled = _first_brazil_row(redrawn=False)
    assert resampled == row


@needs_gazetteer
def test_a_region_the_gazetteer_does_not_cover_keeps_its_city():
    assert resample_profile_city(brazil_row(region="ZZ"))["city"] == "Lagoa Real"
    assert resample_profile_city(brazil_row(city=""))["city"] == ""


@needs_gazetteer
def test_a_city_resample_needs_a_profile_id_to_be_stable():
    with pytest.raises(ValueError, match="profile_id"):
        resample_profile_city({"region": "BR", "city": "Lagoa Real"})
