"""The generated anglophone profile subset."""

import re
from datetime import datetime

import pytest

from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA
from src.edit_regen.data.profiles.synthesis import CITY_RESAMPLE_NORMALIZER
from src.edit_regen.data.profiles.synthesis import RENDER_CHAIN_TAIL, anglophone_manifest
from src.edit_regen.data.profiles.anglophone import (
    ANGLOPHONE_LOCALES,
    NON_EMAIL,
    REFERENCE_DATE,
    AnglophoneProfiles,
)


# `[Flat|Apt|Apt.|Unit|Suite N[A-C], ]<building number> <street name>`, on one line.
STREET_LINE = re.compile(r"(?:(?:Flat|Apt\.?|Unit|Suite) \d+[A-C]?, )?\d\w* [^\n]+")
# Day-first and month-first numerals, the two spelled-out orders, and ISO.
BIRTH_DATE_FORMATS = ("%d/%m/%Y", "%m/%d/%Y", "%d %B %Y", "%B %d, %Y", "%Y-%m-%d")


def _ages_implied_by(rendered):
    """Every age on `REFERENCE_DATE` that some reading of the rendered date gives."""
    ages = set()
    for layout in BIRTH_DATE_FORMATS:
        try:
            born = datetime.strptime(rendered, layout).date()
        except ValueError:
            continue
        ages.add(REFERENCE_DATE.year - born.year
                 - ((REFERENCE_DATE.month, REFERENCE_DATE.day) < (born.month, born.day)))
    assert ages, f"{rendered!r} is in none of the birth-date layouts"
    return ages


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
        # The email belongs to the person named: every pattern spells the surname.
        local, _, domain = row["email"].partition("@")
        assert "@" not in domain and "." in domain
        assert NON_EMAIL.sub("", row["last_name"].casefold()) in local
        # One line, `number street` with an optional unit in front, so the
        # shapes can compose the rest of the address around it.
        assert STREET_LINE.fullmatch(row["address"]), row["address"]
        # The stated age is the one the date of birth implies.
        assert 18 <= int(row["age"]) <= 90
        assert int(row["age"]) in _ages_implied_by(row["date_of_birth"]), row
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
    assert manifest["row_normalizer"] == f"{CITY_RESAMPLE_NORMALIZER}+{RENDER_CHAIN_TAIL}"
    assert sum(manifest["locales"].values()) == pytest.approx(1.0)
    assert manifest["faker_version"]
