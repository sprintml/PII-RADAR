"""Tests for the per-run cache of the mask-coverage pooling (`src/detection_bench/benchmarks/population_cache.py`)."""

import json

import pandas as pd
import pytest

from src.detection_bench.benchmarks import population_cache as cache
from src.detection_bench.benchmarks import replacement
from src.detection_bench.benchmarks import selection as s

TEXT = "John Smith met Alice"
# P(copy) per source token as PII-RADAR stores it; only `John Smith` is gold.
GATE = [[0, 4, 0.15], [4, 10, 0.55], [10, 14, 0.95], [14, 20, 0.35]]
BENCHMARKS = ("nemotron_test", "spy_legal")
SYSTEMS = ("radar", "pii_radar")
KINDS = frozenset({"PERSON_NAME"})


def record() -> dict:
    return dict(text=TEXT, scrubbed_text=TEXT, language="en", radar_copy_probabilities=GATE,
                spans=[dict(start=0, end=10, label="PERSON_NAME", value="John Smith")])


def evaluate(root, benchmark: str, system: str, *, copies: int = 2, copy_threshold: float = 0.6) -> dict:
    folder = root / benchmark
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"documents.{system}.jsonl"
    path.write_text((json.dumps(record()) + "\n") * copies)
    return s.evaluate_file(path, cache_dir=root / "cache", copy_threshold=copy_threshold, kinds=KINDS,
                           scoring_policy="mask_coverage")


@pytest.fixture
def results(tmp_path) -> list[dict]:
    return [evaluate(tmp_path, benchmark, system) for benchmark in BENCHMARKS for system in SYSTEMS]


def no_reads(monkeypatch) -> None:
    monkeypatch.setattr(replacement, "_read_documents", lambda *args: pytest.fail("cached run re-read its records"))


@pytest.mark.parametrize("workers", [1, 2])
def test_frames_match_full_population_before_and_after_caching(results, monkeypatch, workers):
    expected = replacement.full_population(results, [*SYSTEMS, "missing"], include_estimated=True)
    first = cache.full_population(results, [*SYSTEMS, "missing"], include_estimated=True, workers=workers)
    no_reads(monkeypatch)
    second = cache.full_population(results, [*SYSTEMS, "missing"], include_estimated=True, workers=workers)
    for frames in (first, second):
        for got, want in zip(frames, expected):
            pd.testing.assert_frame_equal(got, want)


def test_a_new_threshold_rereads_only_that_run(tmp_path, results, monkeypatch):
    cache.full_population(results, SYSTEMS)
    moved = evaluate(tmp_path, BENCHMARKS[0], SYSTEMS[0], copy_threshold=0.99)
    rerun = [moved if (r["benchmark"], r["scrubber"]) == (BENCHMARKS[0], SYSTEMS[0]) else r for r in results]
    read = []
    original = replacement._read_documents
    monkeypatch.setattr(replacement, "_read_documents", lambda run, *args: read.append(run["scrubber"])
                        or original(run, *args))
    frame, _ = cache.full_population(rerun, SYSTEMS)
    assert read == [SYSTEMS[0], SYSTEMS[0]]
    pd.testing.assert_frame_equal(frame, replacement.full_population(rerun, SYSTEMS)[0])


def test_population_is_part_of_the_key(results):
    population = {r["benchmark"]: frozenset(replacement._read_documents(r))
                  for r in results if r["scrubber"] == SYSTEMS[0]}
    one = {benchmark: frozenset(sorted(keys)[:1]) for benchmark, keys in population.items()}
    for scored in (population, one):
        got, _ = cache.full_population(results, SYSTEMS, population=scored)
        want, _ = replacement.full_population(results, SYSTEMS, population=scored)
        pd.testing.assert_frame_equal(got, want)


def test_mismatched_inputs_are_refused(tmp_path, results):
    short = evaluate(tmp_path / "short", BENCHMARKS[0], SYSTEMS[1], copies=1)
    mixed = [short if (r["benchmark"], r["scrubber"]) == (BENCHMARKS[0], SYSTEMS[1]) else r for r in results]
    with pytest.raises(ValueError, match="Mismatched input populations"):
        cache.full_population(mixed, SYSTEMS)
