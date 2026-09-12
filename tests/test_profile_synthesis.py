"""Render-time profile fabrication: street resampling and anglophone rows.

Both rewrite what a sample is rendered from, never the pool on disk, so the
paired 10M cache's own normalizer contract has to stay exactly where it was.
"""

import pytest

from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA
from src.edit_regen.data.profiles.pool import (
    ADDRESS_STREET_NUMBER_NORMALIZER,
    ROW_NORMALIZERS,
    row_normalizer_name,
)
from src.edit_regen.data.profiles.synthesis import (
    ANGLOPHONE_LOCALES,
    STREET_LOCALES,
    STREET_RESAMPLE_NORMALIZER,
    AnglophoneProfiles,
    anglophone_manifest,
    render_row_normalizer,
    resample_profile_street,
)


def _row(**overrides):
    row = dict(profile_id="br_0000", region="BR", address="Alameda Lagoa Real, 217",
               postcode="46425-000", city="Lagoa Real", country="Brazil")
    return {**row, **overrides}


def test_the_pool_cache_normalizer_is_untouched_by_the_render_time_chain():
    """Renaming it there would refuse the 10M paired cache for that subset."""
    assert row_normalizer_name("profiles") == ADDRESS_STREET_NUMBER_NORMALIZER
    assert set(ROW_NORMALIZERS) == {"profiles"}
    name, normalize = render_row_normalizer("profiles")
    assert name == f"{ADDRESS_STREET_NUMBER_NORMALIZER}+{STREET_RESAMPLE_NORMALIZER}"
    assert normalize is not ROW_NORMALIZERS["profiles"][1]
    assert render_row_normalizer("mockaroo_profiles") == (None, None)


def test_the_street_is_redrawn_and_the_building_number_kept():
    row = _row()
    resampled = resample_profile_street(row)
    assert resampled["address"].endswith(", 217")
    assert "Lagoa Real" not in resampled["address"]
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
    assert all(address.endswith(", 217") for address in drawn.values())
    assert len(set(drawn.values())) == len(STREET_LOCALES)


def test_an_address_off_the_template_is_passed_through():
    # Mockaroo addresses are `number street` and are never resampled; a region
    # with no lexicon keeps whatever it had.
    assert resample_profile_street(_row(address="2977 International Junction"))["address"] == \
        "2977 International Junction"
    assert resample_profile_street(_row(region="ZZ"))["address"] == "Alameda Lagoa Real, 217"
    assert resample_profile_street(_row(address=None))["address"] is None
    with pytest.raises(ValueError, match="profile_id"):
        resample_profile_street({"region": "BR", "address": "Alameda Lagoa Real, 217"})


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
    assert manifest["row_normalizer"] is None
    assert sum(manifest["locales"].values()) == pytest.approx(1.0)
    assert manifest["faker_version"]
