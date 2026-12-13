"""Stranger null of the surrogate distance and the per-cell regeneration threshold read off it."""

import math

import numpy as np
import pandas as pd
import pytest

from src.detection_bench.benchmarks import calibration
from src.detection_bench.benchmarks.eval import CHANGED_OR_NOT_THRESHOLD, FULL, MISSED, PARTIAL
from src.detection_bench.benchmarks.populations import COLUMNS
from src.detection_bench.benchmarks.radar import REGENERATED, surrogate_distance

NAMES = [f"Person{i:03d} Surname{i:03d}" for i in range(150)]
FEW_NAMES = NAMES[:20]
GENDERS = ["female", "male", "non-binary"]


def _population_rows(benchmark, scrubber, label, values, outcome=MISSED, distance=math.nan):
    return [
        (
            benchmark,
            scrubber,
            f"{benchmark}:{i}",
            label,
            "name",
            value,
            outcome,
            distance,
            None,
        )
        for i, value in enumerate(values)
    ]


def _frame(rows):
    return pd.DataFrame(rows, columns=list(COLUMNS))


def test_gold_pool_dedupes_across_scrubbers_and_drops_partials_surrogates_and_blanks():
    rows = (
        _population_rows("a", "s1", "PERSON_NAME", ["Mary Jones", "Ann Lee", " "])
        + _population_rows("a", "s2", "PERSON_NAME", ["Mary Jones", "Ann Lee"], outcome=FULL)
        + _population_rows("a", "s1", "PERSON_NAME", ["Bob Ray"], outcome=PARTIAL)
        + _population_rows("a", "s1", "PERSON_NAME", ["Alex Carter"], outcome=REGENERATED, distance=0.9)
        + _population_rows("b", "s1", "PERSON_NAME", ["Mary Jones"])
    )
    pool = calibration.gold_pool(_frame(rows))
    assert sorted(pool.value) == ["Ann Lee", "Mary Jones", "Mary Jones"], "one per (benchmark, document, kind, value)"
    assert list(pool.columns) == list(calibration.GOLD_KEY)


def test_null_distances_drop_identical_pairs_and_use_the_surrogate_normalisation():
    rng = np.random.default_rng(0)
    distances = calibration.null_distances(
        ["555-123-4567", "555 123 4567", "555-987-6543"], "PHONE", rng=rng, n_pairs=500
    )
    assert len(distances) < 500, "pairs of the two spellings of one number are no strangers"
    expected = surrogate_distance("555-123-4567", "555-987-6543", "PHONE")
    assert set(np.round(distances, 6)) == {round(expected, 6)}
    assert calibration.null_distances(["x", "x"], "CITY", rng=rng, n_pairs=10).size == 0


def test_null_table_has_one_row_per_cell_plus_pooled_rows_and_is_reproducible():
    gold = calibration.gold_pool(
        _frame(_population_rows("a", "s", "PERSON_NAME", NAMES) + _population_rows("b", "s", "PERSON_NAME", FEW_NAMES))
    )
    table = calibration.null_table(gold, n_pairs=2000)
    assert list(table.columns) == list(calibration.NULL_COLUMNS)
    assert table.set_index(["benchmark", "label"]).index.tolist() == [
        ("a", "PERSON_NAME"),
        ("b", "PERSON_NAME"),
        (calibration.POOLED, "PERSON_NAME"),
    ]
    by_key = table.set_index(["benchmark", "label"])
    assert by_key.loc[("a", "PERSON_NAME"), "n_distinct"] == 150
    assert by_key.loc[(calibration.POOLED, "PERSON_NAME"), "n_spans"] == 170
    assert (table.p0 <= table.p0001).all() and (table.p0001 <= table.p001).all() and (table.p001 <= table.p01).all()
    assert (table.p01 <= table.p50).all()
    assert (table.p50 <= table.p75).all()
    assert (table.p01 > 0).all(), "identical pairs are excluded, so no stranger sits at distance 0"
    pd.testing.assert_frame_equal(calibration.null_table(gold, n_pairs=2000), table)


@pytest.fixture
def null():
    gold = calibration.gold_pool(
        _frame(
            _population_rows("big", "s", "PERSON_NAME", NAMES)
            + _population_rows("small", "s", "PERSON_NAME", FEW_NAMES)
            + _population_rows("big", "s", "GENDER", GENDERS * 40)
            + _population_rows("small", "s", "GENDER", GENDERS)
        )
    )
    return calibration.null_table(gold, n_pairs=2000)


def test_resolution_order_benchmark_then_pooled_then_categorical(null):
    resolve = calibration.resolver(null)
    by_key = null.set_index(["benchmark", "label"])
    quantile = calibration.DEFAULT_QUANTILE
    own = round(by_key.loc[("big", "PERSON_NAME"), quantile], 2)
    pooled = round(by_key.loc[(calibration.POOLED, "PERSON_NAME"), quantile], 2)
    thresholds = calibration.threshold_frame(null).set_index(["benchmark", "label"])
    assert resolve("big", "PERSON_NAME") == own and thresholds.loc[("big", "PERSON_NAME"), "basis"] == "benchmark"
    assert resolve("small", "PERSON_NAME") == pooled and thresholds.loc[("small", "PERSON_NAME"), "basis"] == "pooled"
    assert resolve("big", "GENDER") == CHANGED_OR_NOT_THRESHOLD, "120 spans but three distinct values"
    assert thresholds.loc[("big", "GENDER"), "basis"] == thresholds.loc[("small", "GENDER"), "basis"] == "categorical"
    assert resolve("unknown", "PERSON_NAME") == pooled, "a benchmark without gold falls back to the pool"
    assert resolve("big", "UNSEEN_KIND") == CHANGED_OR_NOT_THRESHOLD
    assert calibration.resolver(null, quantile="p01")("big", "PERSON_NAME") <= own
    assert thresholds.index.tolist() == [
        ("big", "GENDER"),
        ("big", "PERSON_NAME"),
        ("small", "GENDER"),
        ("small", "PERSON_NAME"),
    ]


def test_attach_thresholds_merges_per_benchmark_and_label(null):
    frame = pd.DataFrame(
        {
            "benchmark": ["big", "small", "big"],
            "label": ["PERSON_NAME", "PERSON_NAME", "GENDER"],
            "count": [1, 2, 3],
        }
    )
    attached = calibration.attach_thresholds(frame, null)
    assert attached.basis.tolist() == ["benchmark", "pooled", "categorical"]
    assert attached.radar_threshold.tolist()[2] == CHANGED_OR_NOT_THRESHOLD and attached["count"].tolist() == [1, 2, 3]


def test_load_null_caches_until_a_population_file_changes(tmp_path, monkeypatch):
    path = tmp_path / "big.s.parquet"
    _frame(_population_rows("big", "s", "PERSON_NAME", NAMES)).to_parquet(path, index=False)
    monkeypatch.setattr(calibration, "N_PAIRS", 500)
    cache_dir = tmp_path / "cache"
    first = calibration.load_null([path], cache_dir=cache_dir)
    assert (cache_dir / calibration.CACHE_FILENAME).exists() and (cache_dir / calibration.MANIFEST_FILENAME).exists()
    cached_at = (cache_dir / calibration.CACHE_FILENAME).stat().st_mtime_ns
    pd.testing.assert_frame_equal(calibration.load_null([path], cache_dir=cache_dir), first)
    assert (cache_dir / calibration.CACHE_FILENAME).stat().st_mtime_ns == cached_at, "reused"
    _frame(_population_rows("big", "s", "PERSON_NAME", NAMES + ["New Person"])).to_parquet(path, index=False)
    refreshed = calibration.load_null([path], cache_dir=cache_dir)
    assert refreshed.set_index(["benchmark", "label"]).loc[("big", "PERSON_NAME"), "n_distinct"] == 151


def test_null_pairs_reproduce_the_cells_stored_quantiles_and_the_pooled_row():
    gold = calibration.gold_pool(
        _frame(_population_rows("a", "s", "PERSON_NAME", NAMES) + _population_rows("b", "s", "PERSON_NAME", FEW_NAMES))
    )
    table = calibration.null_table(gold, n_pairs=2000).set_index(["benchmark", "label"])
    pairs = calibration.null_pairs(gold, "a", "PERSON_NAME", n_pairs=2000)
    assert list(pairs.columns) == list(calibration.PAIR_COLUMNS)
    assert len(pairs) == table.loc[("a", "PERSON_NAME"), "n_pairs"]
    assert (pairs.left != pairs.right).all()
    assert pairs.left.str.islower().all(), "both sides are normalised like the surrogates"
    for name, q in calibration.QUANTILE_BY_NAME.items():
        assert np.quantile(pairs.distance, q) == pytest.approx(table.loc[("a", "PERSON_NAME"), name])
    pooled = calibration.null_pairs(gold, calibration.POOLED, "PERSON_NAME", n_pairs=2000)
    assert len(pooled) == table.loc[(calibration.POOLED, "PERSON_NAME"), "n_pairs"]
    assert np.quantile(pooled.distance, 0.001) == pytest.approx(table.loc[(calibration.POOLED, "PERSON_NAME"), "p001"])


def test_load_gold_collapses_the_scrubbers_copies_and_population_files_filter_by_benchmark(tmp_path):
    for scrubber in ("s1", "s2"):
        _frame(_population_rows("a", scrubber, "PERSON_NAME", FEW_NAMES)).to_parquet(
            tmp_path / f"a.{scrubber}.parquet", index=False
        )
    _frame(_population_rows("b", "s1", "PERSON_NAME", FEW_NAMES[:5])).to_parquet(tmp_path / "b.s1.parquet", index=False)
    assert [p.name for p in calibration.population_files(tmp_path, benchmark="a")] == ["a.s1.parquet", "a.s2.parquet"]
    assert len(calibration.population_files(tmp_path)) == 3
    gold = calibration.load_gold(calibration.population_files(tmp_path, benchmark="a"))
    assert list(gold.columns) == list(calibration.GOLD_KEY) and len(gold) == 20, "one row per document, not per scrubber"
