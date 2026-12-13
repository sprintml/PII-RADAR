"""The post-hoc copy-threshold sweep over PII-RADAR's stored gate, on both families of scrubbed files.

Records carry Qwen-style token offsets (the leading space belongs to the token) and a sparse gate. The benchmark
half uses `nemotron_test`, whose gold annotates every person, so precision is defined; the story half uses an
`external/` file whose ground truth is a contact profile, behind a profiles directory pointed at `tmp_path`.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.detection_bench.benchmarks import copy_thresholds as sweep
from src.detection_bench.benchmarks import eval as bench_eval
from src.detection_bench.benchmarks.copy_thresholds import CALIBRATION_SPLIT, EVAL_SPLIT
from src.detection_bench.benchmarks.eval import (
    ALIGNED_TRACK,
    FULL,
    MISSED,
    PRECISION_FROM_MASKS,
)
from src.detection_bench.pii_detect.base import PIIDetection
from src.detection_bench.pii_detect.radar import (
    COPY_PROBABILITIES_COLUMN,
    REDACT_LABEL,
    REDACT_PLACEHOLDER,
    REPLACEMENTS_COLUMN,
)

TEXT = "Contact Ann Lee at ann@example.com before Monday."
# Tokens under the storage ceiling only: "Contact", " at", " before" and "." are copied at every threshold.
GATE = [
    [7, 11, 0.1],  # " Ann"
    [11, 15, 0.3],  # " Lee"
    [18, 22, 0.05],  # " ann"
    [22, 23, 0.2],  # "@"
    [23, 30, 0.6],  # "example"
    [30, 34, 0.6],  # ".com"
    [41, 48, 0.95],  # " Monday"
]
SPANS = [
    {"label": "PERSON_NAME", "start": 8, "end": 15, "value": "Ann Lee"},
    {"label": "EMAIL", "start": 19, "end": 34, "value": "ann@example.com"},
    {"label": "DATE", "start": 42, "end": 48, "value": "Monday"},
]
MASKED_AT_HALF = f"Contact {REDACT_PLACEHOLDER} at {REDACT_PLACEHOLDER}example.com before Monday."


def _record(sample_id: str = "n:1", **columns) -> dict:
    return {
        "sample_id": sample_id,
        "user_id": sample_id,
        "text": TEXT,
        "spans": SPANS,
        "ignore_spans": [],
        "scrubbed_text": "rewritten elsewhere",
        COPY_PROBABILITIES_COLUMN: json.dumps(GATE),
        **columns,
    }


def _write(tmp_path, records, *, benchmark="nemotron_test", scrubber="radar_text"):
    path = tmp_path / benchmark / f"documents.{scrubber}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


# --- story corpus fixtures ---------------------------------------------------------------------------------

STORY_TEXT = "Ann Lee wrote from ann@example.com on Monday about the wheat field."
# Two tokens of the name, three of the address, none of the date: the gate is deliberately incomplete so raising
# the threshold changes the leak counts.
STORY_GATE = [
    [0, 3, 0.1],  # "Ann"
    [3, 7, 0.3],  # " Lee"
    [18, 22, 0.4],  # " ann"
    [22, 23, 0.6],  # "@"
    [23, 36, 0.93],  # "example.com"
]
PROFILE = {
    "profile_id": "privasis_test_1",
    "given_name": "Ann",
    "last_name": "Lee",
    "name": "Ann Lee",
    "email": "ann@example.com",
    "phone_number": "+1-212-555-3842",
}


@pytest.fixture
def story_file(tmp_path, monkeypatch):
    """An `external/<split>.<scrubber>.jsonl` whose profile ground truth lives in a temporary profiles directory."""
    from src.detection_bench.openpii_corpus import profile_values

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "stories.jsonl").write_text(json.dumps(PROFILE) + "\n", encoding="utf-8")
    monkeypatch.setattr(profile_values, "PROFILES_DIR", profiles)

    def _write(records, *, scrubber="radar_text"):
        path = tmp_path / "external" / f"stories.{scrubber}.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        return path

    return _write


def _story_record(user_id: str = PROFILE["profile_id"], *, template: str = "[NAME] wrote from [EMAIL]") -> dict:
    return {
        "user_id": user_id,
        "template": template,
        "text": STORY_TEXT,
        "scrubbed_text": "rewritten elsewhere",
        COPY_PROBABILITIES_COLUMN: json.dumps(STORY_GATE),
    }


# `record_split` hashes the record id, so these two are fixed: everything else in the file would move with it.
EVAL_ID = "n:1"
CALIBRATION_ID = "n:7"


def _half(results: dict, key: str, split: str = EVAL_SPLIT) -> dict:
    """One threshold's result projected onto a split, the way the frames read it."""
    return sweep.split_result(results[key], split)


def _outcomes(span_eval: dict, track: str = ALIGNED_TRACK) -> dict[str, str]:
    return {
        label: next(outcome for outcome, count in counts.items() if count)
        for label, counts in bench_eval.outcome_counts(span_eval, track).items()
    }


# --- gating -------------------------------------------------------------------------------------------------


def test_gated_detections_merge_adjacent_tokens_and_trim_the_leading_space() -> None:
    gate = sweep.parse_gate(json.dumps(GATE))
    at_half = sweep.gated_detections(TEXT, gate, 0.5)
    assert at_half == [
        PIIDetection("PII", "Ann Lee", 8, 15, pytest.approx(0.9), "radar"),
        PIIDetection("PII", "ann@", 19, 23, pytest.approx(0.95), "radar"),
    ]
    # Raising the threshold pulls in the e-mail's tail (one run with the head) and finally the date.
    assert [d.value for d in sweep.gated_detections(TEXT, gate, 0.7)] == ["Ann Lee", "ann@example.com"]
    assert [d.value for d in sweep.gated_detections(TEXT, gate, 0.99)] == ["Ann Lee", "ann@example.com", "Monday"]
    # Nothing sits under 0.05, and a gated run of pure whitespace is dropped.
    assert sweep.gated_detections(TEXT, gate, 0.05) == []
    assert sweep.gated_detections("a  b", [(1, 3, 0.1)], 0.5) == []
    # A token starting before the previous one ended (a multi-byte character split over tokens) still joins the run.
    assert [d.value for d in sweep.gated_detections("xé y", [(1, 2, 0.1), (1, 2, 0.2), (2, 4, 0.1)], 0.5)] == ["é y"]
    with pytest.raises(ValueError, match="copy threshold"):
        sweep.gated_detections(TEXT, gate, 0.9995)


def test_parse_gate_accepts_json_strings_lists_and_nothing() -> None:
    assert sweep.parse_gate(None) == [] and sweep.parse_gate("") == [] and sweep.parse_gate("[]") == []
    assert sweep.parse_gate([[7, 11, 0.1]]) == [(7, 11, 0.1)]
    assert sweep.threshold_key(0.5) == "0.5" and sweep.threshold_key(0.05) == "0.05"
    assert sweep.score_threshold(0.3) == pytest.approx(0.7)


def test_gated_record_masks_the_text_and_drops_the_run_rendering() -> None:
    record = _record(**{REPLACEMENTS_COLUMN: "[]", "radar_profiles": "[]"})
    gated = sweep.gated_record(record, 0.5)
    assert gated["scrubbed_text"] == MASKED_AT_HALF
    assert not {REPLACEMENTS_COLUMN, "radar_profiles", COPY_PROBABILITIES_COLUMN} & set(gated)
    assert gated["spans"] == SPANS and gated["text"] == TEXT


def test_run_agreement_checks_the_gate_against_what_the_run_wrote() -> None:
    redact_record = _record(scrubbed_text=MASKED_AT_HALF)
    assert sweep.run_agreement(redact_record) == {"masks": True, "ledger": None}
    ledger = json.dumps([{"original": "Ann Lee", "replacement": "Bo Ek"}, {"original": "ann@", "replacement": "x"}])
    radar_record = _record(**{REPLACEMENTS_COLUMN: ledger})
    assert sweep.run_agreement(radar_record) == {"masks": None, "ledger": True}
    assert sweep.run_agreement(radar_record, 0.7)["ledger"] is False


# --- sweep ---------------------------------------------------------------------------------------------------


def test_sweep_scores_every_threshold_from_one_pass_and_recall_is_monotone(tmp_path) -> None:
    path = _write(tmp_path, [_record(EVAL_ID)])
    results = sweep.sweep_file(path, (0.1, 0.5, 0.7, 0.99))
    assert list(results) == ["0.1", "0.5", "0.7", "0.99"]
    # The rule is strict (`p < copy_thr`), so at 0.1 the name's own 0.1 token is still copied and only the
    # e-mail's 0.05 token is gated -- ` ann`, the local part, which is the address's one identifying unit
    # (`example.com` is a public provider), so the e-mail is already `full` there (EVAL_VERSION 17).
    assert _outcomes(_half(results, "0.1")["span_eval"]) == {"PERSON_NAME": MISSED, "EMAIL": FULL, "DATE": MISSED}
    assert _outcomes(_half(results, "0.5")["span_eval"]) == {"PERSON_NAME": FULL, "EMAIL": FULL, "DATE": MISSED}
    assert _outcomes(_half(results, "0.7")["span_eval"]) == {"PERSON_NAME": FULL, "EMAIL": FULL, "DATE": MISSED}
    assert _outcomes(_half(results, "0.99")["span_eval"]) == {"PERSON_NAME": FULL, "EMAIL": FULL, "DATE": FULL}
    half = _half(results, "0.5")
    assert half["scrubber"] == "radar_text" and half["benchmark"] == "nemotron_test"
    assert half[sweep.THRESHOLD_KEY] == 0.5 and half[sweep.ROWS_WITHOUT_GATE_KEY] == 0
    assert half[sweep.SPLIT_KEY] == EVAL_SPLIT and results["0.5"]["heldout_fraction"] == sweep.HELDOUT_FRACTION
    # Scored as a masker: the aligned track carries the masks and no rewriter sub-result exists.
    assert half["span_eval"]["track_records"] == {ALIGNED_TRACK: 1}
    assert half["span_eval"]["radar"] is None
    assert all(bucket == [] for bucket in half["span_eval"]["examples"].values()), "the sweep keeps no examples"
    prf = bench_eval.detection_prf(half["span_eval"])
    assert prf["precision_source"] == PRECISION_FROM_MASKS and prf["tp"] == 2 and prf["fp"] == 0
    # The record went to one half, so the other saw nothing at all.
    assert _half(results, "0.5", CALIBRATION_SPLIT)["span_eval"]["records"] == 0
    with pytest.raises(ValueError, match="distinct"):
        sweep.sweep_file(path, (0.5, 0.5))
    with pytest.raises(ValueError, match="neither a benchmark directory"):
        sweep.sweep_file(_write(tmp_path, [_record()], benchmark="some_corpus"))


def test_the_grid_is_every_tenth_plus_the_corner() -> None:
    assert sweep.COPY_THRESHOLDS == (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.995, 0.999)
    assert sweep.COPY_THRESHOLDS[-1] == sweep.STORED_COPY_PROBABILITY_CEILING
    assert sweep.DEFAULT_COPY_THRESHOLD in sweep.COPY_THRESHOLDS


def test_records_are_split_by_their_own_id_not_their_position(tmp_path) -> None:
    # The split follows the document, so the same record lands in the same half whatever else is in the file.
    assert sweep.record_split({"sample_id": CALIBRATION_ID}, 0) == CALIBRATION_SPLIT
    assert sweep.record_split({"sample_id": EVAL_ID}, 3) == EVAL_SPLIT
    assert sweep.record_split({"user_id": EVAL_ID}, 0) == EVAL_SPLIT, "user_id is the fallback id"
    # A record with no id at all falls back to its position, which is at least stable within the file.
    assert sweep.record_key({}, 7) == "7" and sweep.record_key({"sample_id": "a", "user_id": "b"}, 0) == "a"
    with pytest.raises(ValueError, match="held-out fraction"):
        sweep.record_split({"sample_id": EVAL_ID}, 0, fraction=0.0)
    # Every record is held out at fraction 1 - epsilon, none at epsilon: the rule is a hash bucket, not a counter.
    assert sweep.record_split({"sample_id": EVAL_ID}, 0, fraction=0.999) == CALIBRATION_SPLIT

    path = _write(tmp_path, [_record(CALIBRATION_ID), _record(EVAL_ID)])
    results = sweep.sweep_file(path, (0.5,))
    assert _half(results, "0.5", CALIBRATION_SPLIT)["span_eval"]["records"] == 1
    assert _half(results, "0.5", EVAL_SPLIT)["span_eval"]["records"] == 1


def test_records_without_the_column_gate_nothing_and_are_counted(tmp_path) -> None:
    bare = {key: value for key, value in _record(EVAL_ID).items() if key != COPY_PROBABILITIES_COLUMN}
    path = _write(tmp_path, [bare, _record("n:2")])
    assert not sweep.has_gate(path)
    results = sweep.sweep_file(path, (0.99,))
    assert results["0.99"][sweep.ROWS_WITHOUT_GATE_KEY] == 1
    # Both records are on the evaluation side, one gated and one not.
    counts = bench_eval.outcome_counts(_half(results, "0.99")["span_eval"], ALIGNED_TRACK)
    assert counts["PERSON_NAME"][FULL] == 1 and counts["PERSON_NAME"][MISSED] == 1


def test_cache_round_trip_and_invalidation(tmp_path) -> None:
    path = _write(tmp_path, [_record(EVAL_ID)])
    cache_dir = tmp_path / "cache"
    assert sweep.has_gate(path) and not sweep.is_cached(path, cache_dir=cache_dir)
    first = sweep.sweep_or_load(path, (0.5, 0.7), cache_dir=cache_dir)
    assert [r[sweep.THRESHOLD_KEY] for r in first] == [0.5, 0.7]
    cache_path = sweep.cache_path_for(path, cache_dir)
    assert cache_path.name == "nemotron_test.radar_text.copy_thresholds.json"
    # The recompute stored the whole standard grid, so any of its thresholds is a cache hit now.
    assert sweep.is_cached(path, sweep.COPY_THRESHOLDS, cache_dir=cache_dir)
    assert sweep.load_cached(path, (0.99,), cache_dir=cache_dir)[0][sweep.THRESHOLD_KEY] == 0.99
    assert not sweep.is_cached(path, (0.123,), cache_dir=cache_dir)
    extra = sweep.sweep_or_load(path, (0.123,), cache_dir=cache_dir)
    assert extra[0][sweep.THRESHOLD_KEY] == 0.123 and sweep.is_cached(path, (0.123, 0.5), cache_dir=cache_dir)
    # A rewritten source invalidates the cache through its stamp.
    path.write_text(path.read_text() + json.dumps(_record("n:2")) + "\n")
    assert not sweep.is_cached(path, cache_dir=cache_dir)
    assert sweep.split_result(sweep.sweep_or_load(path, (0.5,), cache_dir=cache_dir)[0], EVAL_SPLIT)["span_eval"][
        "records"
    ] == 2


def test_sweep_or_load_many_matches_the_single_sweep_and_fills_the_cache(tmp_path) -> None:
    path = _write(tmp_path, [_record(CALIBRATION_ID), _record(EVAL_ID)])
    single = sweep.sweep_or_load(path, cache_dir=tmp_path / "single")
    cache_dir = tmp_path / "many"
    # Three workers for one file: the grid is dealt into three chunks scored apart and merged into one cache.
    many = sweep.sweep_or_load_many([path], workers=3, cache_dir=cache_dir)
    assert many == [single]
    assert sweep.is_cached(path, cache_dir=cache_dir)
    assert sweep.load_cached(path, cache_dir=cache_dir) == single
    assert sweep.sweep_or_load_many([path], workers=3, cache_dir=cache_dir) == many, "a cache hit"
    assert sweep.sweep_or_load_many([], workers=3, cache_dir=cache_dir) == []


@pytest.mark.parametrize(
    ("grid", "n_chunks", "expected"),
    [
        ((0.1, 0.5, 0.9), 2, [(0.1, 0.9), (0.5,)]),
        ((0.1, 0.5), 5, [(0.1,), (0.5,)]),
        ((0.1, 0.5, 0.9), 0, [(0.1, 0.5, 0.9)]),
    ],
)
def test_threshold_chunks_deal_the_grid_round_robin(grid, n_chunks, expected) -> None:
    assert sweep.threshold_chunks(grid, n_chunks) == expected
    grid = sweep.sweep_grid((0.123, 0.5))
    assert grid[:2] == (0.123, 0.5) and len(grid) == len(set(grid)) == len(sweep.COPY_THRESHOLDS) + 1


def test_sweep_results_carry_the_spill_and_char_counters(tmp_path) -> None:
    # ` before`, the clean token right after the e-mail, gated at 0.2: a plain false positive at 0.5, and at 0.7 the
    # e-mail's run swallows it, so the one mask over `ann@example.com before` spills (EVAL_VERSION 15).
    gate = [*GATE, [34, 41, 0.2]]
    path = _write(tmp_path, [_record(EVAL_ID, **{COPY_PROBABILITIES_COLUMN: json.dumps(gate)})])
    results = sweep.sweep_file(path, (0.5, 0.7))
    half = _half(results, "0.5")["span_eval"]
    assert half[bench_eval.MASK_SPILL_KEY] == {}
    prf = bench_eval.detection_prf(half)
    assert prf["precision"] == prf[bench_eval.PRECISION_RELAXED] == pytest.approx(2 / 3)
    # Token characters only (EVAL_VERSION 17): `Ann Lee` is six, `ann@example.com` thirteen, ` before` six.
    assert half[bench_eval.MASK_CHARS_KEY] == {
        f"{REDACT_LABEL}|PERSON_NAME": 6, f"{REDACT_LABEL}|EMAIL": 3, f"{REDACT_LABEL}|NONE": 6,
    }
    assert half[bench_eval.CHAR_GOLD_KEY] == {"PERSON_NAME": 6, "EMAIL": 13, "DATE": 6}
    assert half[bench_eval.CHAR_FULL_KEY] == {"PERSON_NAME": 6, "EMAIL": 3, "DATE": 0}
    assert bench_eval.char_recall(half) == pytest.approx(9 / 25), "the name and the e-mail's local part"
    assert bench_eval.char_recall(half, mode=bench_eval.RELAXED) == pytest.approx(9 / 25)
    half = _half(results, "0.7")["span_eval"]
    assert half[bench_eval.MASK_SPILL_KEY] == {f"{REDACT_LABEL}|EMAIL": 1}
    strict, relaxed = bench_eval.detection_prf(half), bench_eval.detection_prf(half, mode=bench_eval.RELAXED)
    assert strict["precision"] == pytest.approx(1 / 2) and relaxed["precision"] == 1.0
    assert strict["recall"] == relaxed["recall"] == pytest.approx(2 / 3)
    assert half[bench_eval.MASK_CHARS_KEY] == {
        f"{REDACT_LABEL}|PERSON_NAME": 6, f"{REDACT_LABEL}|EMAIL": 13, f"{REDACT_LABEL}|NONE": 6,
    }
    chars = bench_eval.char_prf(half)
    assert chars["precision"] == pytest.approx(19 / 25) and chars["recall"] == pytest.approx(19 / 25)
    assert chars[bench_eval.CHAR_STRICT] == chars[bench_eval.CHAR_RELAXED] == pytest.approx(19 / 25), "both spans whole"
    frame = sweep.sweep_frame(results.values(), (EVAL_SPLIT,))
    assert list(frame.precision) == pytest.approx([2 / 3, 1 / 2]) and list(frame.spills) == [0, 1]
    assert list(frame.char_precision) == pytest.approx([9 / 15, 19 / 25])
    assert list(frame.char_recall) == pytest.approx([9 / 25, 19 / 25])
    assert list(frame[bench_eval.CHAR_RELAXED]) == pytest.approx([9 / 25, 19 / 25])
    relaxed_frame = sweep.sweep_frame(results.values(), (EVAL_SPLIT,), mode=bench_eval.RELAXED)
    assert list(relaxed_frame.precision) == pytest.approx([2 / 3, 1.0])


def test_frames_carry_the_threshold_and_pick_the_best_one(tmp_path) -> None:
    path = _write(tmp_path, [_record(EVAL_ID)])
    results = sweep.sweep_or_load(path, (0.1, 0.5, 0.99), cache_dir=tmp_path / "cache")
    frame = sweep.sweep_frame(results, (EVAL_SPLIT,))
    assert list(frame[sweep.THRESHOLD_KEY]) == [0.1, 0.5, 0.99]
    assert list(frame[sweep.SCORE_THRESHOLD_KEY]) == pytest.approx([0.9, 0.5, 0.01])
    assert set(frame[sweep.SPLIT_KEY]) == {EVAL_SPLIT}
    assert list(frame.precision_source) == [PRECISION_FROM_MASKS] * 3
    # At 0.1 the gate covers the e-mail's local part, its one identifying unit (EVAL_VERSION 17); at 0.5 the name too.
    assert list(frame.recall) == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert frame.recall.is_monotonic_increasing
    best = sweep.best_threshold_frame(frame).iloc[0]
    assert best.best_copy_threshold == 0.99 and best.best_f1 == pytest.approx(1.0)
    assert best.f1_at_default == pytest.approx(2 * (1.0 * (2 / 3)) / (1.0 + 2 / 3))
    labels = sweep.label_recall_sweep_frame(results)
    assert set(labels[sweep.THRESHOLD_KEY]) == {0.1, 0.5, 0.99} and set(labels[sweep.SPLIT_KEY]) == {EVAL_SPLIT}
    at_half = labels.loc[labels[sweep.THRESHOLD_KEY] == 0.5].set_index("label")
    assert at_half.loc["PERSON_NAME", "recall_strict"] == 1.0 and at_half.loc["EMAIL", "recall_lenient"] == 1.0


def test_the_threshold_is_calibrated_on_one_split_and_reported_on_the_other(tmp_path) -> None:
    # Both records have the same shape, so the threshold the calibration tenth picks is the one the other half
    # would have picked too: the date is gated at 0.99 and nowhere below it.
    path = _write(tmp_path, [_record(CALIBRATION_ID), _record(EVAL_ID)])
    results = sweep.sweep_or_load(path, cache_dir=tmp_path / "cache")
    frame = sweep.sweep_frame(results)
    assert set(frame[sweep.SPLIT_KEY]) == {CALIBRATION_SPLIT, EVAL_SPLIT}
    calibrated = sweep.calibrated_frame(frame)
    assert len(calibrated) == 1
    row = calibrated.iloc[0]
    assert row.calibrated_copy_threshold == 0.99 and row.oracle_copy_threshold == 0.99
    assert row.f1 == pytest.approx(1.0) and row.gap_vs_oracle == pytest.approx(0.0)
    assert row.f1_at_default < row.f1, "0.5 leaves the date untouched"
    assert row.records_calibration == 1 and row.records_eval == 1
    # A frame with only one split cannot calibrate.
    assert sweep.calibrated_frame(sweep.sweep_frame(results, (EVAL_SPLIT,))).empty


# --- story corpora -----------------------------------------------------------------------------------------


def test_classify_file_tells_the_two_families_apart() -> None:
    from pathlib import Path

    assert sweep.classify_file(Path("data/detection_bench/scrubbed/nemotron_test/documents.radar.jsonl")) == (
        sweep.BENCHMARK_FAMILY,
        "nemotron_test",
        "nemotron",
        "test",
    )
    # A story file's split stands in for the benchmark column, so both families tabulate alike.
    assert sweep.classify_file(Path("data/detection_bench/scrubbed/external/privasis_english.radar_text.jsonl")) == (
        sweep.CORPUS_FAMILY,
        "privasis_english",
        "external",
        "privasis_english",
    )
    assert sweep.cache_path_for(Path("data/detection_bench/scrubbed/external/privasis_english.radar_text.jsonl")).name == (
        "external.privasis_english.radar_text.copy_thresholds.json"
    )
    # Two corpora in one directory must not share a cache file.
    assert sweep.cache_path_for(Path("data/detection_bench/scrubbed/external/mockaroo_world.radar_text.jsonl")).parent == (
        sweep.STORY_SWEEP_DIR
    )


def _leaks(result: dict) -> dict[str, int]:
    """Full leaks per type; the counters only carry the keys that fired, so an absent one is zero."""
    return {label: stats.get("full_leak", 0) for label, stats in result["record_eval"]["per_type"].items()}


def test_story_sweep_scores_leaks_against_the_profile_at_every_threshold(story_file) -> None:
    path = story_file([_story_record()])
    results = sweep.sweep_file(path, (0.05, 0.2, 0.5))
    assert [r["family"] for r in results.values()] == [sweep.CORPUS_FAMILY] * 3
    none, name_only, both = (_half(results, key) for key in ("0.05", "0.2", "0.5"))
    # No gold spans on a story record: only the leak metrics are filled.
    assert both["span_eval"] is None and both["benchmark"] == "stories" and both["dataset"] == "external"
    assert both["record_eval"]["gt_source"].endswith("stories.jsonl")
    assert both["record_eval"]["records_with_gt"] == 1
    # A value leaks while it survives whole: masking any one of its tokens is enough to remove it. Below every
    # stored probability nothing is gated, `Ann` alone breaks the name, and `ann` breaks the e-mail.
    assert _leaks(none) == {"NAME": 1, "EMAIL": 1, "PHONE": 0}
    assert _leaks(name_only) == {"NAME": 0, "EMAIL": 1, "PHONE": 0}
    assert _leaks(both) == {"NAME": 0, "EMAIL": 0, "PHONE": 0}
    # The phone never occurs in the story, so it is counted but cannot leak at any threshold.
    assert {label: stats["n"] for label, stats in both["record_eval"]["per_type"].items()} == {
        "NAME": 1,
        "EMAIL": 1,
        "PHONE": 1,
    }


def test_story_rows_carry_the_corpus_metrics_and_plot_like_benchmark_rows(story_file) -> None:
    path = story_file([_story_record()])
    results = list(sweep.sweep_file(path, (0.05, 0.2, 0.5)).values())
    frame = sweep.sweep_frame(results, (EVAL_SPLIT,))
    assert list(frame.family) == [sweep.CORPUS_FAMILY] * 3
    assert list(frame[sweep.THRESHOLD_KEY]) == [0.05, 0.2, 0.5]
    # recall = the share of the profile's values the gate removed, rising as more tokens fall under the threshold.
    assert list(frame.recall) == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert frame.recall.is_monotonic_increasing
    # Masks land only on the profile's own values here, so the gate's precision stays 1.
    assert list(frame.precision[1:]) == pytest.approx([1.0, 1.0]) and frame.f1.max() == pytest.approx(1.0)
    assert set(frame.columns) >= {"gt_values", "full_leaks", "interior_fp_rate", "pct_records_fully_clean", "n_masks"}
    types = sweep.type_sweep_frame(results)
    assert set(types.label) == {"NAME", "EMAIL", "PHONE"}
    at_name_only = types.loc[types[sweep.THRESHOLD_KEY] == 0.2].set_index("label")
    assert at_name_only.loc["NAME", "recall"] == 1.0 and at_name_only.loc["EMAIL", "recall"] == 0.0
    # Gold spans are a benchmark thing; the per-label recall frame stays empty for stories.
    assert sweep.label_recall_sweep_frame(results).empty


def test_story_templates_are_deduplicated_like_the_leak_metrics(story_file) -> None:
    twin = _story_record("privasis_test_1")
    path = story_file([_story_record(), twin, _story_record(template="[NAME] wrote again")])
    results = _half(sweep.sweep_file(path, (0.5,)), "0.5")
    assert results["record_eval"]["records"] == 2 and results["record_eval"]["duplicate_records"] == 1
    kept = _half(sweep.sweep_file(path, (0.5,), dedup_templates=False), "0.5")
    assert kept["record_eval"]["records"] == 3 and kept["record_eval"]["duplicate_records"] == 0


def test_story_sweep_caches_under_the_story_directory(story_file, tmp_path) -> None:
    path = story_file([_story_record()])
    cache_dir = tmp_path / "story_cache"
    assert sweep.has_gate(path)
    first = sweep.sweep_or_load(path, (0.5,), cache_dir=cache_dir)
    assert sweep.is_cached(path, (0.5,), cache_dir=cache_dir)
    assert (cache_dir / "external.stories.radar_text.copy_thresholds.json").exists()
    assert sweep.load_cached(path, (0.5,), cache_dir=cache_dir)[0][sweep.SPLITS_KEY] == first[0][sweep.SPLITS_KEY]


def test_sweepable_files_lists_both_families_and_skips_ungated(story_file, tmp_path, monkeypatch) -> None:
    gated = story_file([_story_record()])
    bare = {key: value for key, value in _story_record().items() if key != COPY_PROBABILITIES_COLUMN}
    story_file([bare], scrubber="presidio")
    # The e-mail-obfuscation twins are the same stories with another e-mail format and stay out of the tables.
    (gated.parent / "stories_at.radar_text.jsonl").write_text(gated.read_text(), encoding="utf-8")
    found = sweep.sweepable_files(families=(sweep.CORPUS_FAMILY,), scrubbed_dir=tmp_path)
    assert found == [gated]
    assert sweep.sweepable_files({"nothing"}, families=(sweep.CORPUS_FAMILY,), scrubbed_dir=tmp_path) == []


def test_calibrated_results_replace_the_detections_but_keep_the_rewrite(tmp_path) -> None:
    """The substitution a downstream table uses: PII-RADAR scored at the calibrated threshold, rewrite left alone."""
    path = _write(tmp_path, [_record(CALIBRATION_ID), _record(EVAL_ID)])
    results = sweep.sweep_or_load(path, cache_dir=tmp_path / "cache")
    calibrated = sweep.calibrated_frame(sweep.sweep_frame(results))
    thresholds = sweep.calibrated_thresholds(calibrated)
    assert thresholds == {("nemotron_test", "radar_text"): 0.99}

    # Stand in for the run's own evaluation: a rewriter result carrying the surrogate sub-result and a ledger.
    original = {
        "benchmark": "nemotron_test",
        "dataset": "nemotron",
        "data_type": "test",
        "scrubber": "radar_text",
        "file": str(path),
        "record_eval": {"records": 2},
        "span_eval": {"radar": {"spans": 7}, "ledger_confusion": {"REPLACEMENT|PERSON_NAME": 3}},
    }
    other = {**original, "scrubber": "presidio", "span_eval": {"radar": None}}
    swapped, untouched = sweep.substitute_calibrated([original, other], results, thresholds)
    assert untouched is other, "a scrubber without a calibrated threshold is handed back as it was"
    assert swapped[sweep.THRESHOLD_KEY] == 0.99 and swapped[sweep.SPLIT_KEY] == EVAL_SPLIT
    assert swapped[sweep.CALIBRATED_THRESHOLD_KEY] == 0.99
    # Detections now come from the gate at 0.99; the surrogate sub-result is carried over as it was.
    assert swapped["span_eval"]["radar"] == {"spans": 7}
    # The ledger belongs to the run's own threshold and is not carried, so precision falls to the gate's masks.
    assert not swapped["span_eval"]["ledger_confusion"]
    assert bench_eval.detection_confusion(swapped["span_eval"])[1] == PRECISION_FROM_MASKS
    assert swapped["span_eval"]["track_records"] == {ALIGNED_TRACK: 1}
    assert swapped["record_eval"]["records"] == 1, "the evaluation split, not the whole file"
    # An empty threshold map changes nothing.
    assert sweep.substitute_calibrated([original], results, {})[0] is original


def test_sota_frame_is_the_best_of_the_other_scrubbers_per_metric() -> None:
    """The rule a sweep curve is read against: best value per (group, metric), and who holds it."""
    frame = pd.DataFrame(
        [
            {"benchmark": "nemotron_test", "scrubber": "presidio", "recall": 0.8, "precision": 0.5, "f1": 0.62},
            {"benchmark": "nemotron_test", "scrubber": "scrubadub", "recall": 0.6, "precision": 0.9, "f1": 0.72},
            {"benchmark": "nemotron_test", "scrubber": "radar_text", "recall": 0.99, "precision": 0.99, "f1": 0.99},
            # A single-person benchmark after `blank_precision`: recall only, so no precision or F1 rule.
            {"benchmark": "spy_legal", "scrubber": "presidio", "recall": 0.4, "precision": float("nan"),
             "f1": float("nan")},
        ]
    )
    sota = sweep.sota_frame(frame, exclude=("radar_text",))
    assert {(row.benchmark, row.metric): (row.value, row.scrubber) for row in sota.itertuples()} == {
        ("nemotron_test", "recall"): (0.8, "presidio"),
        ("nemotron_test", "precision"): (0.9, "scrubadub"),
        ("nemotron_test", "f1"): (0.72, "scrubadub"),
        ("spy_legal", "recall"): (0.4, "presidio"),
    }
    # Nothing left after the exclusion, and a metric the frame does not carry, are both empty rather than an error.
    assert sweep.sota_frame(frame, exclude=set(frame.scrubber)).empty
    assert sweep.sota_frame(frame, metrics=("nonesuch",)).empty
