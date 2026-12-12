"""Fixtures that build miniature template-profile caches once per test module."""

from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.edit_regen.data.templates import build_template_profile_cache
from tests.data.templates.builders import (
    person_twins,
    template_rows,
    write_pool,
    write_templates,
)
from tests.support.markers import skip_without_gazetteer


def _builder(root, tmp_path_factory, name, **fixed):
    """A function building (and memoizing) one cache per distinct set of overrides."""
    built = {}

    def build(**overrides):
        key = tuple(sorted(overrides.items()))
        if key not in built:
            cache = tmp_path_factory.mktemp(name) / "cache"
            manifest = build_template_profile_cache(
                cache_path=cache, templates_root=root / "templates", sources=("openpii",),
                profile_root=root / "pool", profile_cache=None, validation_size=4, split_seed=1,
                validation_percent=0, workers=1, chunk_size=2, **fixed, **overrides)
            built[key] = SimpleNamespace(cache=cache, manifest=manifest)
        return built[key]

    return build


@pytest.fixture(scope="module")
def build_cache(tmp_path_factory):
    """`build_cache(**overrides)`: a cache built from the six-row fixture corpus.

    Profile resampling reads the GeoNames snapshot, so the tests using this skip
    without it. Callers must not modify the returned cache.
    """
    skip_without_gazetteer()
    root = tmp_path_factory.mktemp("template_corpus")
    write_pool(root / "pool", "profiles", 40)
    write_pool(root / "pool", "mockaroo_profiles", 40)
    write_templates(root / "templates", "openpii", template_rows())
    return _builder(root, tmp_path_factory, "template_cache")


@pytest.fixture(scope="module")
def default_build(build_cache):
    """The default build of the fixture corpus: three documents, English only."""
    return build_cache()


@pytest.fixture(scope="module")
def build_persons_cache(tmp_path_factory):
    """`build_persons_cache(**overrides)`: the fixture corpus plus multiperson twins, four prefix profiles."""
    skip_without_gazetteer()
    root = tmp_path_factory.mktemp("persons_corpus")
    write_pool(root / "pool", "profiles", 40)
    write_pool(root / "pool", "mockaroo_profiles", 40)
    twins = person_twins()
    write_templates(root / "templates", "openpii",
                    [*template_rows(), {k: v for k, v in twins[1].items() if k != "persons"}])
    (root / "persons" / "openpii" / "parquet").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(twins),
                   root / "persons" / "openpii" / "parquet" / "part-00000.parquet")
    return _builder(root, tmp_path_factory, "persons_cache",
                    persons_root=root / "persons", prefix_profiles=4)
