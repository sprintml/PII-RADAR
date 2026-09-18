"""Render-time profile fabrication: streets, cities, IP versions, anglophone rows.

All four rewrite what a sample is rendered from, never the pool parquet. Three
of them are the template build's alone, so the paired 10M cache's own normalizer
contract has to stay exactly where it was for those; the city resample is the
one that belongs to both chains.
"""

import collections
import ipaddress

import pytest

from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA
from src.edit_regen.data.profiles.pool import (
    CITY_RESAMPLE_NORMALIZER,
    ROW_NORMALIZERS,
    row_normalizer_name,
)
from src.edit_regen.data.profiles.synthesis import (
    ANGLOPHONE_LOCALES,
    CITY_RESAMPLE_SHARE,
    ALPHANUMERIC_POSTCODE_SHARE,
    IPV6_SHARE,
    IP_VERSION_NORMALIZER,
    POSTCODE_FORMAT_NORMALIZER,
    RENDER_CHAIN_TAIL,
    STREET_LOCALES,
    STREET_RESAMPLE_NORMALIZER,
    AnglophoneProfiles,
    anglophone_manifest,
    gazetteer_path,
    load_gazetteer,
    mix_profile_ip_version,
    mix_profile_postcode_format,
    render_row_normalizer,
    resample_profile_city,
    resample_profile_street,
)

needs_gazetteer = pytest.mark.skipif(
    not gazetteer_path().is_file(),
    reason=f"the pinned GeoNames snapshot is not at {gazetteer_path()}",
)


FULL_ADDRESS = "Alameda Lagoa Real, 217, 46425-000, Lagoa Real, Brazil"


def _row(**overrides):
    row = dict(profile_id="br_0000", region="BR", address=FULL_ADDRESS,
               postcode="46425-000", city="Lagoa Real", country="Brazil")
    return {**row, **overrides}


def test_the_pool_cache_chain_is_the_city_resample_and_nothing_else():
    """What a subset's pool cache records; renaming it refuses that cache.

    Every subset records the same one rewrite now: the address is no longer
    reshaped, so a cached profile states whatever the pool stated.
    """
    for subset in ("profiles", "mockaroo_profiles", "anglophone_profiles"):
        assert row_normalizer_name(subset) == CITY_RESAMPLE_NORMALIZER
    # The street resample, the postcode mixing and the IP mixing stay the
    # template build's alone -- naming them here would refuse the 10M paired
    # cache for a change the pool cache never made.
    name, normalize = render_row_normalizer("profiles")
    assert name == (f"{STREET_RESAMPLE_NORMALIZER}+{CITY_RESAMPLE_NORMALIZER}"
                    f"+{RENDER_CHAIN_TAIL}")
    assert normalize is not ROW_NORMALIZERS["profiles"][1]


@needs_gazetteer
def test_every_subset_mixes_ip_versions_whether_or_not_it_has_another_rewrite():
    """A subset left out of the chain would render IPv4 only for its rows."""
    for subset in ("mockaroo_profiles", "anglophone_profiles"):
        name, normalize = render_row_normalizer(subset)
        assert name == f"{CITY_RESAMPLE_NORMALIZER}+{RENDER_CHAIN_TAIL}"
        assert normalize is not None
    # The `profiles` chain redraws the street and the city before it mixes, and
    # leaves the address the shape the pool wrote it in.
    _, normalize = render_row_normalizer("profiles")
    rendered = normalize(_row(ip_address="8.8.4.4"))
    assert rendered["address"].count(",") == 4
    # The postcode may have been rewritten by the same chain, so the tail is
    # checked against what the row ended up stating rather than against the
    # pool's own value.
    assert f", 217, {rendered['postcode']}, Lagoa Real, Brazil" in rendered["address"]
    assert not rendered["address"].startswith("Alameda Lagoa Real")
    assert ipaddress.ip_address(rendered["ip_address"])


def test_a_quarter_of_the_postcodes_are_rewritten_with_letters_in():
    """The gate saw 99% digits in the slot and 47% letters in the benchmark."""
    rows = [_row(profile_id=f"profiles:{index}") for index in range(4_000)]
    mixed = [mix_profile_postcode_format(row) for row in rows]
    lettered = [row for row in mixed if any(c.isalpha() for c in row["postcode"])]
    assert len(lettered) == pytest.approx(
        ALPHANUMERIC_POSTCODE_SHARE * len(rows), rel=0.1
    )
    # A rewritten row states the one postcode everywhere, so the text profile
    # and the document never disagree about it.
    for row in lettered:
        assert row["postcode"] in row["address"]
        assert "46425-000" not in row["address"]
    # The rest are passed through untouched, value and address alike.
    for row in mixed:
        if row not in lettered:
            assert row["postcode"] == "46425-000"
    # Stable per profile: the same row is rewritten the same way every time.
    assert mix_profile_postcode_format(rows[0]) == mixed[0]
    assert POSTCODE_FORMAT_NORMALIZER in RENDER_CHAIN_TAIL


def test_a_row_stating_no_postcode_is_passed_through():
    row = _row(postcode="")
    assert mix_profile_postcode_format(row) == dict(row)


def test_the_street_is_redrawn_and_everything_after_it_kept():
    row = _row()
    resampled = resample_profile_street(row)
    assert resampled["address"].endswith(", 217, 46425-000, Lagoa Real, Brazil")
    assert not resampled["address"].startswith("Alameda Lagoa Real")
    # Nothing else moves: the city, postcode and country still say where it is.
    assert {key: value for key, value in resampled.items() if key != "address"} == \
        {key: value for key, value in row.items() if key != "address"}


def test_a_street_is_stable_for_one_profile_and_differs_between_profiles():
    first = resample_profile_street(_row())["address"]
    assert first == resample_profile_street(_row())["address"]
    others = {resample_profile_street(_row(profile_id=f"br_{index:04d}"))["address"]
              for index in range(1, 40)}
    assert first not in others or len(others) > 30


def test_every_region_of_the_subset_has_a_street_lexicon():
    drawn = {
        region: resample_profile_street(_row(region=region, profile_id=f"{region}_1"))["address"]
        for region in STREET_LOCALES
    }
    assert all(address.endswith(", 217, 46425-000, Lagoa Real, Brazil")
               for address in drawn.values())
    assert len(set(drawn.values())) == len(STREET_LOCALES)


def test_an_address_off_the_template_is_passed_through():
    # Mockaroo addresses are `number street` and are never resampled; a region
    # with no lexicon keeps whatever it had.
    assert resample_profile_street(_row(address="2977 International Junction"))["address"] == \
        "2977 International Junction"
    assert resample_profile_street(_row(region="ZZ"))["address"] == FULL_ADDRESS
    assert resample_profile_street(_row(address=None))["address"] is None
    with pytest.raises(ValueError, match="profile_id"):
        resample_profile_street({"region": "BR", "address": FULL_ADDRESS,
                                 "postcode": "46425-000", "city": "Lagoa Real",
                                 "country": "Brazil"})


@needs_gazetteer
def test_cities_are_redrawn_from_the_rows_own_country_by_population():
    gazetteer = load_gazetteer()
    drawn = collections.Counter(
        resample_profile_city(_row(profile_id=f"br_{index:05d}"))["city"]
        for index in range(8_000)
    )
    kept = drawn.pop("Lagoa Real")
    assert 1 - kept / 8_000 == pytest.approx(CITY_RESAMPLE_SHARE, abs=0.03)
    # Every redrawn city is a real Brazilian one, and the big ones come up more
    # often than the small ones without crowding them out.
    assert set(drawn) <= set(gazetteer["BR"][0])
    assert drawn["São Paulo"] > drawn.most_common()[-1][1]
    assert len(drawn) > 200


@needs_gazetteer
def test_a_profiles_city_is_stable_and_replaces_the_city_inside_its_address():
    """Otherwise a pool cache built without the street resample states two cities."""
    row = _row(profile_id="br_00001")
    resampled = resample_profile_city(row)
    assert resampled == resample_profile_city(dict(row))
    if resampled["city"] != row["city"]:
        # Every mention moves together: the street's stem and the restated tail.
        assert resampled["address"] == (
            f"Alameda {resampled['city']}, 217, 46425-000, {resampled['city']}, Brazil")
    # The render-time chain resamples the street first, so there is nothing of
    # the old city left in the address by the time this runs.
    faked = resample_profile_city({**row, "address": "Rua Silva, 217"})
    assert faked["address"] == "Rua Silva, 217"


@needs_gazetteer
def test_a_region_the_gazetteer_does_not_cover_keeps_its_city():
    assert resample_profile_city(_row(region="ZZ"))["city"] == "Lagoa Real"
    assert resample_profile_city(_row(city=""))["city"] == ""
    with pytest.raises(ValueError, match="profile_id"):
        resample_profile_city({"region": "BR", "city": "Lagoa Real"})


def _mixed(count=4000):
    return [mix_profile_ip_version(_row(profile_id=f"br_{index:05d}", ip_address="8.8.4.4"))
            ["ip_address"] for index in range(count)]


def test_about_half_the_profiles_are_rewritten_to_ipv6_and_the_rest_are_untouched():
    versions = collections.Counter(ipaddress.ip_address(value).version for value in _mixed())
    assert versions[6] / sum(versions.values()) == pytest.approx(IPV6_SHARE, abs=0.03)
    assert all(value == "8.8.4.4" for value in _mixed()
               if ipaddress.ip_address(value).version == 4)


def test_a_profiles_ip_version_and_address_are_stable_and_distinct_per_profile():
    """A person is v4 or v6 in every document, and on both sides of a pair."""
    row = _row(profile_id="br_0007", ip_address="8.8.4.4")
    assert mix_profile_ip_version(row) == mix_profile_ip_version(dict(row))
    drawn = [value for value in _mixed() if ipaddress.ip_address(value).version == 6]
    assert len(set(drawn)) == len(drawn)


def test_every_rendered_ipv6_address_is_canonical_and_globally_routable():
    drawn = [value for value in _mixed() if ":" in value]
    parsed = [ipaddress.IPv6Address(value) for value in drawn]
    # RFC 5952: lowercase, no leading zeros, one `::` over the longest zero run.
    assert all(str(address) == value for address, value in zip(parsed, drawn))
    # Global unicast only, so no documentation, 6to4 or protocol-assignment
    # prefix reaches a document. `is_global` is the interpreter's own view of
    # the carve-outs `IPV6_RESERVED_PREFIXES` spells out.
    assert all(address.is_global for address in parsed)
    # Both layouts appear: a compressed zero run and all eight groups written.
    compressed = collections.Counter("::" in value for value in drawn)
    assert compressed[True] > 0 and compressed[False] > 0


def test_a_row_stating_no_ip_address_is_passed_through():
    assert "ip_address" not in mix_profile_ip_version(_row())
    assert mix_profile_ip_version(_row(ip_address=""))["ip_address"] == ""
    with pytest.raises(ValueError, match="profile_id"):
        mix_profile_ip_version({"ip_address": "8.8.4.4"})


def test_generated_profiles_state_every_field_and_repeat_for_one_ordinal():
    pool = AnglophoneProfiles(500)
    assert len(pool) == 500
    row = pool[7]
    assert row == AnglophoneProfiles(500)[7]
    assert row["profile_id"] == "ang_00000007"
    assert set(TEN_M_PROFILE_SCHEMA.keys) <= set(row)
    assert all(row[key] for key in TEN_M_PROFILE_SCHEMA.keys)
    with pytest.raises(IndexError):
        pool[500]


def test_generated_profiles_are_internally_consistent_and_anglophone():
    pool = AnglophoneProfiles(4_000)
    rows = [pool[index] for index in range(4_000)]
    regions = {locale.region for locale in ANGLOPHONE_LOCALES}
    assert {row["region"] for row in rows} == regions
    for row in rows[:200]:
        # The name, the email and the address all belong to the same person,
        # and the address is one line so the shapes can compose around it.
        assert row["email"].count("@") == 1
        assert "\n" not in row["address"] and row["address"][0].isdigit() or "," in row["address"]
        assert 18 <= int(row["age"]) <= 90
        assert row["date_of_birth"][-4:].isdigit() or row["date_of_birth"][:4].isdigit()
    # What the pool never states: UK/US postcodes, short state codes, GB/US.
    assert {row["country"] for row in rows} >= {"GB", "US", "United Kingdom", "United States"}
    assert any(len(row["state"]) <= 3 for row in rows)
    assert any(any(character.isalpha() for character in row["postcode"]) for row in rows)


def test_the_manifest_records_what_the_generated_subset_was():
    manifest = anglophone_manifest(AnglophoneProfiles(1_234, seed=5))
    assert manifest["record_count"] == 1_234
    assert manifest["seed"] == 5
    # Generated rows are rewritten before rendering too, so the subset records
    # the chain rather than claiming it went through none.
    assert manifest["row_normalizer"] == (
        f"{CITY_RESAMPLE_NORMALIZER}+{RENDER_CHAIN_TAIL}")
    assert sum(manifest["locales"].values()) == pytest.approx(1.0)
    assert manifest["faker_version"]
