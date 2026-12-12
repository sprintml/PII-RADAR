"""The `data` package boundary: its public exports and its independence from `models`."""

import importlib

import pytest

import src.radar.data as data

CORE_MODULES = (
    "base",
    "cache_utils",
    "collator",
    "contracts",
    "factory",
    "natural",
    "profiles.pool",
    "profiles.serialization",
    "registry",
    "text_document",
)


def test_every_declared_public_data_export_resolves():
    assert "SyntheticPIITextDataset" not in data.__all__
    for name in data.__all__:
        assert getattr(data, name) is not None


@pytest.mark.parametrize("module", CORE_MODULES)
def test_data_core_modules_do_not_import_models(module):
    source = importlib.import_module(f"src.radar.data.{module}").__file__
    assert source
    assert "src.radar.models" not in open(source, encoding="utf-8").read()
