"""Units extracted from `datagen/synth_profiles` during the refactor: shared draws, shard IO, documents."""

import numpy as np
import pytest

from src.edit_regen.datagen.pii_quality.checks.identifiers import PASSPORT_PATTERN_BY_REGION
from src.edit_regen.datagen.synth_profiles import documents, record
from src.edit_regen.datagen.synth_profiles.constants import DIGITS
from src.edit_regen.datagen.synth_profiles.rng import generator_for, random_string
from src.edit_regen.datagen.synth_profiles.writer import (
    MANIFEST_FILE,
    parquet_shards,
    read_manifest,
    shard_stem,
    write_jsonl,
    write_manifest,
)


def test_random_string_is_one_vectorized_draw():
    rng, twin = generator_for("t", 1), generator_for("t", 1)
    expected = "".join(DIGITS[i] for i in twin.integers(0, len(DIGITS), size=7))
    assert random_string(rng, DIGITS, 7) == expected
    assert rng.integers(0, 1 << 30) == twin.integers(0, 1 << 30)


def test_random_string_of_no_length_draws_nothing():
    rng, twin = generator_for("t", 2), generator_for("t", 2)
    assert random_string(rng, DIGITS, 0) == ""
    assert random_string(rng, DIGITS, -3) == ""
    assert rng.integers(0, 1 << 30) == twin.integers(0, 1 << 30)


def test_shard_stem():
    assert shard_stem(3, 256) == "part-00003-of-00256"


def test_parquet_shards_requires_shards(tmp_path):
    with pytest.raises(FileNotFoundError, match="no parquet shards under"):
        parquet_shards(tmp_path)
    (tmp_path / "parquet").mkdir()
    (tmp_path / "parquet" / "b.parquet").touch()
    (tmp_path / "parquet" / "a.parquet").touch()
    assert [path.name for path in parquet_shards(tmp_path)] == ["a.parquet", "b.parquet"]


def test_manifest_round_trip_and_absent_manifest(tmp_path):
    assert read_manifest(tmp_path) == {}
    write_manifest(tmp_path / "root" / MANIFEST_FILE, {"b": 1, "a": [2]})
    assert read_manifest(tmp_path / "root") == {"a": [2], "b": 1}


def test_write_jsonl_key_order(tmp_path):
    import gzip

    write_jsonl(tmp_path / "s.jsonl.gz", [{"b": "ż", "a": 1}])
    write_jsonl(tmp_path / "u.jsonl.gz", [{"b": "ż", "a": 1}], sort_keys=False)
    assert gzip.open(tmp_path / "s.jsonl.gz", "rt", encoding="utf-8").read() == '{"a": 1, "b": "ż"}\n'
    assert gzip.open(tmp_path / "u.jsonl.gz", "rt", encoding="utf-8").read() == '{"b": "ż", "a": 1}\n'


def test_documented_passport_format_is_matched():
    region = sorted(PASSPORT_PATTERN_BY_REGION)[0]
    value, provenance = documents.passport_for(region, generator_for("passport", region))
    assert provenance == f"pattern:{region}"
    assert PASSPORT_PATTERN_BY_REGION[region].fullmatch(value)


def test_undocumented_documents_fall_back_to_shapes():
    rng = generator_for("documents", "XX")
    passport, passport_source = documents.passport_for("XX", rng)
    license_number, license_source = documents.driver_license_for("XX", rng)
    assert passport_source == "icao_shape_only" and passport[:2].isalpha() and passport[2:].isdigit()
    assert license_source == "format_only:no_pattern" and len(license_number) == 10


def test_fill_iban_without_a_country_draws_nothing():
    rng, twin = generator_for("iban"), generator_for("iban")
    values, provenance = {}, {}
    record.fill_iban(values, provenance, None, rng)
    assert values == {"iban": None} and provenance == {"iban": "absent:not_an_iban_country"}
    assert rng.integers(0, 1 << 30) == twin.integers(0, 1 << 30)
    record.fill_iban(values, provenance, "DE", np.random.Generator(np.random.PCG64(0)))
    assert values["iban"].startswith("DE") and provenance["iban"] == "arithmetic:mod97"
