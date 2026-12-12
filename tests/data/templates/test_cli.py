"""The `precompute_template_profiles` entrypoint."""

import sys

import pytest

from src.edit_regen.data.commands import precompute_template_profiles as command


@pytest.fixture
def recorded_build(monkeypatch):
    """Replace the build with a stub that records its keyword arguments."""
    recorded: dict = {}

    def fake_build(**kwargs):
        recorded.update(kwargs)
        return {"statistics": {}, "max_required_upsample_factor": 1, "upsample_factor": 10,
                "skipped": {}}

    monkeypatch.setattr(command, "build_template_profile_cache", fake_build)
    return recorded


def _run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["precompute_template_profiles", *arguments])
    command.main()


def test_the_cli_derives_the_output_name_and_records_its_arguments(monkeypatch, recorded_build):
    """One entrypoint builds every cache; its options name the directory."""
    _run(monkeypatch, "--workers", "8", "--language", "all", "--renders-per-document", "4")
    assert recorded_build["cache_path"].endswith("openpii_privasis_multilingual_v7_x4")
    assert recorded_build["build_command"] == (
        "bash bash_scripts/cache/precompute_template_profiles.bash "
        "--workers 8 --language all --renders-per-document 4"
    )


def test_an_explicit_output_overrides_the_derived_name(monkeypatch, recorded_build):
    _run(monkeypatch, "--output", "cache dir")
    assert recorded_build["cache_path"] == "cache dir"


def test_an_unknown_source_is_refused(monkeypatch, recorded_build):
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--source", "bogus")
