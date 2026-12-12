"""Short forms of administrative subdivisions."""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.edit_regen.data.profiles.source import DEFAULT_SOURCE_ROOT
from src.edit_regen.data.templates.subdivisions import short_subdivision, strip_subdivision_type

# The `profiles` subset of the pool the code table was written against, read
# where the pool build reads it; absent on hosts without the shared dataset.
POOL_SHARDS = sorted((Path(DEFAULT_SOURCE_ROOT) / "profiles" / "parquet").glob("*.parquet"))


@pytest.mark.parametrize("region,name,expected", [
    ("US", "Texas", "TX"), ("AU", "New South Wales", "NSW"), ("DE", "Bayern", "BY"),
    ("DE", "Bavaria", "BY"), ("BR", "São Paulo", "SP"), ("BR", "Sao Paulo", "SP"),
    ("FR", "Île-de-France", "IDF"), ("PL", "Łódź Voivodeship", "LD"),
    ("GB", "England", "ENG"), ("SE", "Västra Götaland", "O"),
])
def test_official_codes_are_matched_accent_and_case_folded(region, name, expected):
    assert short_subdivision(region, name) == expected
    assert short_subdivision(region, name.upper()) == expected
    assert short_subdivision("ZZ", name) in (None, strip_subdivision_type(name))


@pytest.mark.parametrize("name,expected", [
    ("Provincie Noord-Brabant", "Noord-Brabant"), ("Kanton Zürich", "Zürich"),
    ("Region Hovedstaden", "Hovedstaden"), ("Canton de Genève", "Genève"),
    ("Co. Cork", "Cork"), ("Bahia", None),
])
def test_a_redundant_type_word_is_a_short_form_of_its_own(name, expected):
    assert strip_subdivision_type(name) == expected


@pytest.mark.skipif(not POOL_SHARDS, reason=f"no profile pool shards under {DEFAULT_SOURCE_ROOT}")
def test_the_code_table_still_covers_the_pool_it_was_written_for():
    """A re-exported pool that renamed its states must not shorten silently."""
    table = pq.read_table(POOL_SHARDS[0], columns=["region", "state"])
    seen = {(region, state) for region, state in
            zip(table["region"].to_pylist(), table["state"].to_pylist()) if state}
    covered = sum(1 for region, state in seen if short_subdivision(region, state))
    # The nine `ours` regions are the ones the table was written against; a
    # rename shows up here long before it shows up as a flat `state_shortened`.
    assert covered / len(seen) > 0.75, sorted(
        f"{region} {state}" for region, state in seen if not short_subdivision(region, state)
    )
