"""Fixtures for the profile-pool tests: a built miniature pool cache."""

import json
from types import SimpleNamespace

import pytest

from src.edit_regen.data.profiles.pool_cache import build_pooled_profile_cache
from tests.data.profiles.pool_rows import (
    MOCKAROO_COUNT,
    OURS_COUNT,
    VALIDATION_SIZE,
    PoolSplit,
    pool_row,
    write_pool_parquet,
)
from tests.support.markers import skip_without_gazetteer


@pytest.fixture(scope="module")
def pool_cache(tmp_path_factory):
    """A cache of 64 `profiles` and 32 sparse `mockaroo_profiles` rows (needs the gazetteer)."""
    skip_without_gazetteer()
    source = tmp_path_factory.mktemp("pool_source")
    write_pool_parquet(source, "profiles", [pool_row(index) for index in range(OURS_COUNT)])
    write_pool_parquet(
        source,
        "mockaroo_profiles",
        # Mockaroo rows are structurally sparse; nulls must survive the round trip.
        [pool_row(index, state=None, national_id=None, source="mockaroo",
                  address=f"{index} Mockaroo Street") for index in range(MOCKAROO_COUNT)],
    )
    destination = tmp_path_factory.mktemp("pool_cache") / "cache"
    manifest = build_pooled_profile_cache(
        cache_path=destination, source_root=source, validation_size=VALIDATION_SIZE,
        split_seed=123, workers=1, chunk_size=16, force=True,
    )
    return SimpleNamespace(root=destination, manifest=manifest, source=source)


@pytest.fixture(scope="module")
def open_split(pool_cache):
    """`open_split(subset, split)`: one split of the built cache."""
    return lambda subset, split: PoolSplit(pool_cache.root, subset, split)


@pytest.fixture(scope="module")
def subset_manifest(pool_cache):
    """`subset_manifest(subset)`: that subset's manifest as written on disk."""
    return lambda subset: json.loads((pool_cache.root / subset / "manifest.json").read_text())
