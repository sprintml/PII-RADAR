"""Span-level benchmark evaluation on toy records that carry their own gold spans."""

import json
import math
import os

import pytest

from src.detection_bench.benchmarks import eval as bench_eval
from src.detection_bench.benchmarks import radar as radar_mod
from src.detection_bench.benchmarks import shapes as shapes_mod
from src.detection_bench.benchmarks.eval import (
    ALIGNED_TRACK,
    FULL,
    HANDLED_FULL,
    HANDLED_PARTIAL,
    IDENTITY_ONLY,
    INSERTED_AT_GOLD,
    MISSED,
    PARTIAL,
    PRECISION_FROM_DIFF,
    PRECISION_FROM_MASKS,
    PRECISION_FROM_REPLACEMENTS,
    PRIMARY_TRACK,
    REPLACEMENT_LABEL,
    UNAPPLIED,
    UNHANDLED,
    UNLOCATED,
    VALUE_TRACK,
    WORD_LABEL,
    detection_prf,
    evaluate_benchmark_file,
    evaluate_or_load,
    file_frame,
    is_cached,
    is_complete,
    ledger_confusion_frame,
    load_cached,
    mask_type_accuracy,
    precision_by_mask_label,
    precision_by_pair_label,
    recall_by_label,
    record_groups,
    replacement_outcome,
    track_recall,
)
from src.detection_bench.random_split.leak_metrics import ValueMatcher

TEXT = (
    "Dear Mary Jones, your account mary@example.com was accessed on 2024-01-02 from 12 Oak Street, "
    "Springfield by a nurse. Age 34, born 1934."
)
VALUES = [
    ("PERSON_NAME", "Mary Jones"),
    ("EMAIL", "mary@example.com"),
    ("DATE", "2024-01-02"),
    ("ADDRESS", "12 Oak Street"),
    ("CITY", "Springfield"),
    ("OCCUPATION", "nurse"),
    ("AGE", "34"),
]


def _span(label, value, **extra):
    start = TEXT.index(value)
    return {
        "start": start,
        "end": start + len(value),
        "label": label,
        "value": value,
        **extra,
    }


def _record(scrubbed, *, sample_id="b:1", spans=None, meta=None, **columns):
    spans = [_span(label, value) for label, value in VALUES] if spans is None else spans
    record = {
        "sample_id": sample_id,
        "user_id": sample_id,
        "text": TEXT,
        "spans": spans,
        "ignore_spans": [],
        "scrubbed_text": scrubbed,
        **columns,
    }
    if meta is not None:
        record["meta"] = meta
    return record


def _write(tmp_path, records, *, benchmark="nemotron_test", scrubber="toy"):
    path = tmp_path / benchmark / f"documents.{scrubber}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _outcomes(span_eval, track):
    return {
        label: {o: c for o, c in counts.items() if c}
        for label, counts in bench_eval.outcome_counts(span_eval, track).items()
    }


MASKED = (
    TEXT.replace("Mary Jones", "[MASKED_PERSON]")
    .replace("mary@example.com", "[MASKED_EMAIL_ADDRESS]")
    .replace(
        "Oak Street", "[MASKED_LOCATION]"
    )  # covers 10 of the 13 address characters
)


def test_aligned_track_judges_each_gold_span_by_its_identifying_units(tmp_path):
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(MASKED)]))[
        "span_eval"
    ]
    assert (
        span_eval["track_records"] == {ALIGNED_TRACK: 1} and span_eval["n_masks"] == 3
    )
    aligned = _outcomes(span_eval, ALIGNED_TRACK)
    assert aligned["PERSON_NAME"] == {FULL: 1} and aligned["EMAIL"] == {FULL: 1}
    # The mask over `Oak Street` covers the address's one identifying unit (`Oak`; `Street` is a street-type word
    # and the two-digit house number no unit), so the span is full although three of its characters survive.
    assert aligned["ADDRESS"] == {FULL: 1}
    assert (
        aligned["DATE"] == {MISSED: 1}
        and aligned["CITY"] == {MISSED: 1}
        and aligned["AGE"] == {MISSED: 1}
    )
    assert _outcomes(span_eval, PRIMARY_TRACK) == aligned, (
        "an aligned record's primary track is the aligned one"
    )
    # The character level counts the characters of `\w+` tokens only: `Mary Jones` is nine, not ten.
    assert span_eval[bench_eval.CHAR_GOLD_KEY] == {
        "PERSON_NAME": 9, "EMAIL": 14, "DATE": 8, "ADDRESS": 11, "CITY": 11, "OCCUPATION": 5, "AGE": 2,
    }
    removed = {label: n for label, n in span_eval[bench_eval.CHAR_REMOVED_KEY].items() if n}
    assert removed == {"PERSON_NAME": 9, "EMAIL": 14, "ADDRESS": 9}, "integers: the covered token characters"
    full = {label: n for label, n in span_eval[bench_eval.CHAR_FULL_KEY].items() if n}
    assert full == removed, "every covered token is covered whole, so the strict reading equals the relaxed one"
    assert span_eval[bench_eval.MASK_CHARS_KEY] == {
        "PERSON|PERSON_NAME": 9, "EMAIL_ADDRESS|EMAIL": 14, "LOCATION|ADDRESS": 9,
    }
    assert bench_eval.char_prf(span_eval) == {
        "gold_chars": 60, "tp": 32, "fp": 0, "ignored": 0, "precision": 1.0, "recall": pytest.approx(32 / 60),
        "mode": bench_eval.STRICT, bench_eval.CHAR_STRICT: pytest.approx(32 / 60),
        bench_eval.CHAR_RELAXED: pytest.approx(32 / 60), "f1": pytest.approx(16 / 23),
        "source": bench_eval.TOKENS_FROM_MASKS,
    }
    relaxed = bench_eval.char_prf(span_eval, mode=bench_eval.RELAXED)
    assert relaxed["recall"] == pytest.approx(32 / 60) and relaxed["f1"] == pytest.approx(16 / 23)
    assert relaxed["precision"] == 1.0, "character precision has no mode"
    assert span_eval["exact_boundary"] == {"PERSON_NAME": 1, "EMAIL": 1}
    assert span_eval["gold_confusion"] == {
        "PERSON_NAME|PERSON": 1,
        "EMAIL|EMAIL_ADDRESS": 1,
        "ADDRESS|LOCATION": 1,
    }
    assert span_eval["mask_confusion"] == {
        "PERSON|PERSON_NAME": 1,
        "EMAIL_ADDRESS|EMAIL": 1,
        "LOCATION|ADDRESS": 1,
    }
    prf = detection_prf(span_eval)
    assert prf["precision"] == 1.0 and prf["recall_strict"] == pytest.approx(3 / 7)
    assert mask_type_accuracy(span_eval) == {"masks": 3, "matched": 3, "accuracy": 1.0}


def test_value_track_runs_on_aligned_records_too_with_boundary_guards(tmp_path):
    scrubbed = MASKED.replace(
        "Age 34", "Age [MASKED_AGE]"
    )  # "1934" stays: `34` must not leak through it
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))[
        "span_eval"
    ]
    value = _outcomes(span_eval, VALUE_TRACK)
    assert value["AGE"] == {FULL: 1}, (
        "word-boundary guard: 34 inside 1934 is not a leak"
    )
    assert (
        value["PERSON_NAME"] == {FULL: 1}
        and value["DATE"] == {MISSED: 1}
        and value["CITY"] == {MISSED: 1}
    )
    assert value["ADDRESS"] == {FULL: 1}, "the value search cannot see coverage; the unit `Oak` is gone either way"
    assert _outcomes(span_eval, ALIGNED_TRACK)["ADDRESS"] == {FULL: 1}


def test_one_mask_over_two_gold_spans_is_one_hit_and_two_recalls(tmp_path):
    spans = [_span("PERSON_NAME", "Mary"), _span("PERSON_NAME", "Jones")]
    scrubbed = TEXT.replace("Mary Jones", "[MASKED_PERSON]")
    span_eval = evaluate_benchmark_file(
        _write(tmp_path, [_record(scrubbed, spans=spans)])
    )["span_eval"]
    assert _outcomes(span_eval, ALIGNED_TRACK) == {"PERSON_NAME": {FULL: 2}}
    assert span_eval["mask_confusion"] == {"PERSON|PERSON_NAME": 1}
    assert span_eval["gold_confusion"] == {"PERSON_NAME|PERSON": 2}


def test_type_accuracy_counts_matched_masks_over_all_masks(tmp_path):
    scrubbed = (
        TEXT.replace("2024-01-02", "[MASKED_PERSON]")  # wrong class
        .replace("Springfield", "[MASKED_UNKNOWN]")  # untyped label
        .replace("nurse", "[MASKED_PERSON]")  # OCCUPATION is not a class any mask label names
        .replace("mary@example.com", "[MASKED_EMAIL_ADDRESS]")  # matched
        .replace("accessed", "[MASKED_PERSON]")  # no gold span underneath
    )
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))[
        "span_eval"
    ]
    assert mask_type_accuracy(span_eval) == {"masks": 5, "matched": 1, "accuracy": pytest.approx(1 / 5)}
    by_label = precision_by_mask_label(span_eval)
    assert by_label["PERSON"] == {"tp": 2, "fp": 1, "spills": 0, "precision": pytest.approx(2 / 3)}, (
        "detection precision ignores the type"
    )
    assert detection_prf(span_eval)["precision"] == pytest.approx(4 / 5), "type accuracy is at most the precision"


def test_rewritten_prose_takes_the_value_track_only(tmp_path):
    scrubbed = "Dear customer Jones, your account was accessed on 2024-01-02. Nothing else to see."
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))[
        "span_eval"
    ]
    assert (
        span_eval["track_records"] == {VALUE_TRACK: 1}
        and span_eval["mask_confusion"] == {}
    )
    assert not any(key.startswith(ALIGNED_TRACK) for key in span_eval["span_outcomes"])
    value = _outcomes(span_eval, VALUE_TRACK)
    assert value["DATE"] == {MISSED: 1} and value["EMAIL"] == {FULL: 1}
    assert value["PERSON_NAME"] == {PARTIAL: 1}, "a surviving surname is a partial leak"
    assert _outcomes(span_eval, PRIMARY_TRACK) == value
    assert math.isnan(detection_prf(span_eval)["precision"])


def test_breakdown_axes_come_from_record_meta_and_privasis_span_fields(tmp_path):
    nemotron = _record(MASKED, meta={"locale": "us", "document_format": "structured"})
    span_eval = evaluate_benchmark_file(_write(tmp_path, [nemotron]))["span_eval"]
    assert span_eval["group_outcomes"]["locale|us|PERSON_NAME|full"] == 1
    assert span_eval["group_outcomes"]["document_format|structured|DATE|missed"] == 1
    assert (
        record_groups({"meta": None}, "nemotron_test") == []
        and record_groups({}, "nemotron_test") == []
    )
    assert record_groups({"language": "de"}, "pii_masking_300k_validation") == [
        ("language", "de")
    ]

    spans = [
        _span(
            "PERSON_NAME", "Mary Jones", section="profile", sanitization_option="drop"
        ),
        _span("DATE", "2024-01-02", section="event", sanitization_option="abstract"),
    ]
    privasis = _record(MASKED, spans=spans, meta={"region": "IN"})
    span_eval = evaluate_benchmark_file(
        _write(tmp_path, [privasis], benchmark="privasis_zero_hard")
    )["span_eval"]
    assert span_eval["group_outcomes"]["section|profile|PERSON_NAME|full"] == 1
    assert span_eval["group_outcomes"]["sanitization_option|abstract|DATE|missed"] == 1
    assert span_eval["group_outcomes"]["region|IN|DATE|missed"] == 1


def test_redact_axes_come_from_language_script_meta_and_span_disclosure_fields(tmp_path):
    spans = [
        _span("PERSON_NAME", "Mary Jones", disclosed="true", disclosure_form="complete", sensitivity_tier="LOW"),
        _span("DATE", "2024-01-02", disclosed="false", disclosure_form="partial", sensitivity_tier="HIGH"),
    ]
    meta = {"format": "email", "domain": "HR", "code_switching": "heavy", "difficulty": "hard", "official_split": "1"}
    record = _record(MASKED, spans=spans, meta=meta, language="fr_ca", script="Latn")
    span_eval = evaluate_benchmark_file(_write(tmp_path, [record], benchmark="redact_full"))["span_eval"]
    groups = span_eval["group_outcomes"]
    assert groups["language|fr_ca|PERSON_NAME|full"] == 1 and groups["script|Latn|DATE|missed"] == 1
    assert groups["format|email|PERSON_NAME|full"] == 1 and groups["official_split|1|DATE|missed"] == 1
    assert groups["domain|HR|DATE|missed"] == 1 and groups["code_switching|heavy|DATE|missed"] == 1
    assert groups["disclosure_form|partial|DATE|missed"] == 1 and groups["sensitivity_tier|LOW|PERSON_NAME|full"] == 1
    assert groups["disclosed|false|DATE|missed"] == 1


def test_replacement_outcomes_and_anonymizer_status(tmp_path):
    pairs = [
        {"original": "Mary Jones", "replacement": "Alex Carter"},
        {
            "original": "12 Oak Street, Springfield",
            "replacement": "9 Elm Road, Shelbyville",
        },  # superstring
        {
            "original": "2024",
            "replacement": "2024",
        },  # identity pair naming part of the date
    ]
    rewritten = TEXT.replace("Mary Jones", "Alex Carter").replace(
        "12 Oak Street, Springfield", "9 Elm Road, Shelbyville"
    )
    first = _record(
        rewritten,
        sample_id="b:1",
        anonymizer_status="ok",
        anonymizer_replacements=json.dumps(pairs),
        anonymizer_unmatched=2,
    )
    second = _record(
        TEXT.replace("Jones", "Smith"),
        sample_id="b:2",
        anonymizer_status="ok",
        anonymizer_replacements=json.dumps(
            [{"original": "Jones", "replacement": "Smith"}]
        ),
        anonymizer_unmatched=0,
    )
    third = _record(
        TEXT,
        sample_id="b:3",
        anonymizer_status="bad_json",
        anonymizer_replacements="[]",
        anonymizer_unmatched=0,
    )
    anonymizer = evaluate_benchmark_file(_write(tmp_path, [first, second, third]))[
        "span_eval"
    ]["anonymizer"]
    assert anonymizer["records"] == 3 and anonymizer["status_counts"] == {
        "ok": 2,
        "bad_json": 1,
    }
    assert (
        anonymizer["pairs_total"] == 4
        and anonymizer["identity_pairs"] == 1
        and anonymizer["unmatched_total"] == 2
    )
    outcomes = anonymizer["replacement_outcomes"]
    assert (
        outcomes[f"PERSON_NAME|{HANDLED_FULL}"] == 1
        and outcomes[f"PERSON_NAME|{HANDLED_PARTIAL}"] == 1
    )
    assert (
        outcomes[f"ADDRESS|{HANDLED_FULL}"] == 1
        and outcomes[f"CITY|{HANDLED_FULL}"] == 1
    )
    assert (
        outcomes[f"DATE|{IDENTITY_ONLY}"] == 1 and outcomes[f"EMAIL|{UNHANDLED}"] == 3
    )
    assert (
        evaluate_benchmark_file(_write(tmp_path, [_record(MASKED)], scrubber="plain"))[
            "span_eval"
        ]["anonymizer"]
        is None
    )


def test_replacement_outcome_rules_directly():
    matcher = ValueMatcher()
    assert (
        replacement_outcome(matcher, "Sophia Patel", ["Dr. Sophia Patel"], [])
        == HANDLED_FULL
    )
    assert (
        replacement_outcome(matcher, "Sophia Patel", ["Patel"], []) == HANDLED_PARTIAL
    )
    assert replacement_outcome(matcher, "Sophia Patel", ["Dr"], []) == UNHANDLED, (
        "two characters are no evidence"
    )
    assert (
        replacement_outcome(matcher, "Sophia Patel", [], ["Sophia Patel"])
        == IDENTITY_ONLY
    )
    assert replacement_outcome(matcher, "mjones88", ["jones88"], []) == UNHANDLED, (
        "word boundaries apply inside values"
    )


def test_max_examples_caps_both_layers(tmp_path):
    path = _write(
        tmp_path, [_record(TEXT, sample_id="b:1"), _record(TEXT, sample_id="b:2")]
    )
    result = evaluate_benchmark_file(path, max_examples=1)
    assert all(
        len(examples) == 1 for examples in result["span_eval"]["examples"].values()
    )
    assert all(
        len(examples) == 1 for examples in result["record_eval"]["examples"].values()
    )
    example = result["span_eval"]["examples"][f"{ALIGNED_TRACK}|DATE|{MISSED}"][0]
    assert (
        example["value"] == "2024-01-02"
        and "2024-01-02" in example["context"]
        and len(example["context"]) < len(TEXT)
    )
    assert all(
        len(examples) == 2
        for examples in evaluate_benchmark_file(path, max_examples=None)["span_eval"][
            "examples"
        ].values()
    )


def test_non_benchmark_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        evaluate_benchmark_file(
            _write(tmp_path, [_record(MASKED)], benchmark="some_corpus")
        )


def test_cache_hits_until_the_source_or_the_eval_changes(tmp_path, monkeypatch):
    path = _write(tmp_path, [_record(MASKED)])
    cache_dir = tmp_path / "cache"
    assert not is_cached(path, cache_dir=cache_dir)
    first = evaluate_or_load(path, cache_dir=cache_dir)
    assert is_cached(path, cache_dir=cache_dir), "the header alone decides currency"
    assert load_cached(path, cache_dir=cache_dir) == first and not list(
        cache_dir.glob("*.partial")
    )

    def boom(*_args, **_kwargs):
        raise AssertionError("cache should have been used")

    monkeypatch.setattr(bench_eval, "evaluate_benchmark_file", boom)
    assert evaluate_or_load(path, cache_dir=cache_dir) == first
    monkeypatch.undo()

    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    assert not is_cached(path, cache_dir=cache_dir)
    assert load_cached(path, cache_dir=cache_dir) is None, (
        "a touched source invalidates the entry"
    )
    assert evaluate_or_load(path, cache_dir=cache_dir) == first
    monkeypatch.setattr(bench_eval, "EVAL_VERSION", bench_eval.EVAL_VERSION + 1)
    assert load_cached(path, cache_dir=cache_dir) is None, (
        "a new eval version invalidates the entry"
    )


def test_is_complete_compares_the_row_count_with_the_registry(tmp_path):
    assert not is_complete(_write(tmp_path, [_record(MASKED)])), (
        "nemotron_test expects 100,000 rows"
    )
    assert is_complete(_write(tmp_path, [_record(MASKED)], benchmark="unknown_dir")), (
        "no expectation, nothing to check"
    )


def test_summaries_are_nan_without_support():
    empty = {
        "span_outcomes": {},
        bench_eval.CHAR_GOLD_KEY: {},
        bench_eval.CHAR_FULL_KEY: {},
        bench_eval.CHAR_REMOVED_KEY: {},
        "gold_confusion": {},
        "mask_confusion": {},
    }
    assert math.isnan(track_recall(empty, PRIMARY_TRACK)["recall_strict"])
    assert math.isnan(bench_eval.char_recall(empty)) and math.isnan(bench_eval.char_recall(empty, mode=bench_eval.RELAXED))
    assert math.isnan(bench_eval.char_prf(empty)["precision"]) and bench_eval.char_recall_by_label(empty) == {}
    assert math.isnan(mask_type_accuracy(empty)["accuracy"]) and math.isnan(
        detection_prf(empty)["f1"]
    )
    assert recall_by_label(empty, PRIMARY_TRACK) == {}
    assert math.isnan(bench_eval.radar_summary({"spans": 0, "distances": {}})["regeneration_rate"])


def test_file_frame_has_one_row_per_result_with_the_headline_columns(tmp_path):
    result = evaluate_benchmark_file(
        _write(tmp_path, [_record(MASKED)], scrubber="presidio_t07")
    )
    frame = file_frame([result])
    assert len(frame) == 1
    row = frame.iloc[0]
    assert (
        row["benchmark"] == "nemotron_test"
        and row["dataset"] == "nemotron"
        and row["scrubber"] == "presidio_t07"
    )
    assert (
        row["base_scrubber"] == "presidio"
        and row["threshold"] == 0.7
        and not row["rewrite"]
    )
    assert (
        row["recall"] == pytest.approx(3 / 7)
        and row["precision"] == 1.0
        and row["aligned_share"] == 1.0
    )
    assert row["precision_source"] == PRECISION_FROM_MASKS and row["tp"] == 3 and row["fp"] == 0
    assert row["type_accuracy"] == 1.0 and row["masks_matched"] == 3
    assert math.isnan(row["regeneration_rate"]) and row["spans_judged"] == 0
    assert result["span_eval"]["ledger_confusion"] == {}


# --- Replacement-pair precision (rewrite scrubbers) ----------------------------------------------------------


def test_ledger_pairs_are_judged_like_masks_once_applied(tmp_path):
    pairs = [
        {"original": "Mary Jones", "replacement": "Alex Carter"},  # gold hit
        {"original": "Mary Jones", "replacement": "Alex Carter"},  # duplicate original: counted once
        {"original": "accessed", "replacement": "opened"},  # prose: false positive
        {"original": "1934", "replacement": "1950"},  # over an ignore span
        {"original": "Springfield", "replacement": "Shelbyville"},  # never applied: survives
        {"original": "Bob Smith", "replacement": "Carl Doe"},  # not in the text
    ]
    rewritten = (
        TEXT.replace("Mary Jones", "Alex Carter")
        .replace("accessed", "opened")
        .replace("1934", "1950")
    )
    record = _record(
        rewritten,
        anonymizer_status="ok",
        anonymizer_replacements=json.dumps(pairs),
        anonymizer_unmatched=0,
    )
    record["ignore_spans"] = [_span("DATE", "1934")]
    result = evaluate_benchmark_file(
        _write(tmp_path, [record], scrubber="anonymizer_4b")
    )
    span_eval = result["span_eval"]
    assert span_eval["ledger_confusion"] == {
        f"{REPLACEMENT_LABEL}|PERSON_NAME": 1,
        f"{REPLACEMENT_LABEL}|NONE": 1,
        f"{REPLACEMENT_LABEL}|IGNORED": 1,
    }
    assert span_eval["ledger_skipped"] == {UNAPPLIED: 1, UNLOCATED: 1}
    prf = detection_prf(span_eval)
    assert prf["precision_source"] == PRECISION_FROM_REPLACEMENTS
    assert prf["tp"] == 1 and prf["fp"] == 1 and prf["ignored"] == 1
    assert prf["precision"] == 0.5
    # No masks, so the recall behind F1 is the value track: only the name is gone.
    recall = 1 / 7
    assert prf["recall_strict"] == pytest.approx(recall)
    assert prf["f1"] == pytest.approx(2 * 0.5 * recall / (0.5 + recall))
    assert precision_by_pair_label(span_eval) == {
        REPLACEMENT_LABEL: {"tp": 1, "fp": 1, "spills": 0, "precision": 0.5}
    }
    row = file_frame([result]).iloc[0]
    assert row["precision"] == 0.5 and row["precision_source"] == PRECISION_FROM_REPLACEMENTS
    assert row["tp"] == 1 and row["fp"] == 1
    assert span_eval["ledger_skipped"] == {UNAPPLIED: 1, UNLOCATED: 1}
    frame = ledger_confusion_frame([result])
    assert sorted(frame.gold_label) == ["IGNORED", "NONE", "PERSON_NAME"]
    assert set(frame.pair_label) == {REPLACEMENT_LABEL}


def test_openpipe_ledger_pairs_carry_their_claimed_type(tmp_path):
    pairs = [
        {"original": "mary@example.com", "replacement": "x@y.com", "pii_type": "EMAIL"},
        {"original": "accessed", "replacement": "opened", "pii_type": "ORGANIZATION"},
    ]
    rewritten = TEXT.replace("mary@example.com", "x@y.com").replace("accessed", "opened")
    result = evaluate_benchmark_file(
        _write(
            tmp_path,
            [_record(rewritten, openpipe_replacements=json.dumps(pairs))],
            scrubber="openpipe_radar",
        )
    )
    span_eval = result["span_eval"]
    assert span_eval["ledger_confusion"] == {"EMAIL|EMAIL": 1, "ORGANIZATION|NONE": 1}
    assert span_eval["ledger_skipped"] == {}
    by_label = precision_by_pair_label(span_eval)
    assert by_label["EMAIL"]["precision"] == 1.0 and by_label["ORGANIZATION"]["precision"] == 0.0


def test_ledgerless_rewriter_precision_counts_changed_words(tmp_path):
    # Two gold words replaced, one prose word replaced, punctuation changed: 2 hits, 1 false positive, no more.
    rewritten = TEXT.replace("Mary Jones", "Alex Carter").replace("accessed", "opened").replace(",", ";")
    result = evaluate_benchmark_file(_write(tmp_path, [_record(rewritten)], scrubber="privasis_cleaner"))
    span_eval = result["span_eval"]
    assert span_eval["word_confusion"] == {f"{WORD_LABEL}|PERSON_NAME": 2, f"{WORD_LABEL}|NONE": 1}
    assert span_eval["diff_skipped"] == {}
    prf = detection_prf(span_eval)
    assert prf["precision_source"] == PRECISION_FROM_DIFF and prf["tp"] == 2 and prf["fp"] == 1
    assert prf["precision"] == pytest.approx(2 / 3)
    # Recall is the primary track: the name is gone, the six other values survive.
    assert prf["recall_strict"] == pytest.approx(1 / 7) and not math.isnan(prf["f1"])
    row = file_frame([result]).iloc[0]
    assert row["tp"] == 2 and row["fp"] == 1 and row["precision_source"] == PRECISION_FROM_DIFF


def test_diff_precision_skips_words_inserted_at_a_gold_span_and_charges_others(tmp_path):
    rewritten = TEXT.replace("Mary Jones", "Mary Jones Smith").replace("a nurse", "a very tired nurse")
    span_eval = evaluate_benchmark_file(
        _write(tmp_path, [_record(rewritten)], scrubber="privasis_cleaner")
    )["span_eval"]
    assert span_eval["diff_skipped"] == {INSERTED_AT_GOLD: 1}
    assert span_eval["word_confusion"] == {f"{WORD_LABEL}|NONE": 2}


def test_ledger_precision_wins_over_the_word_diff(tmp_path):
    pairs = [{"original": "Mary Jones", "replacement": "Alex Carter"}]
    rewritten = TEXT.replace("Mary Jones", "Alex Carter").replace("accessed", "opened")
    span_eval = evaluate_benchmark_file(
        _write(tmp_path, [_record(rewritten, anonymizer_replacements=json.dumps(pairs))], scrubber="anonymizer_4b")
    )["span_eval"]
    assert span_eval["word_confusion"] == {f"{WORD_LABEL}|PERSON_NAME": 2, f"{WORD_LABEL}|NONE": 1}
    prf = detection_prf(span_eval)
    assert prf["precision_source"] == PRECISION_FROM_REPLACEMENTS and prf["precision"] == 1.0


def test_files_without_any_detection_have_no_precision(tmp_path):
    # A punctuation-only rewrite changes no word, so the ledgerless rewriter has nothing to judge.
    prf = detection_prf(
        evaluate_benchmark_file(
            _write(tmp_path, [_record(TEXT.replace(",", ";"))], scrubber="privasis_cleaner")
        )["span_eval"]
    )
    assert prf["precision_source"] is None and math.isnan(prf["precision"]) and math.isnan(prf["f1"])


# --- Regenerated values (rewrite scrubbers) ------------------------------------------------------------------


def _radar(tmp_path, records, scrubber):
    return evaluate_benchmark_file(_write(tmp_path, records, scrubber=scrubber))["span_eval"]["radar"]


def test_radar_is_computed_for_rewrite_scrubbers_only(tmp_path):
    assert _radar(tmp_path, [_record(MASKED)], "toy") is None
    radar = _radar(tmp_path, [_record(TEXT, anonymizer_status="no_pii", anonymizer_replacements="[]")], "anonymizer_4b")
    assert radar["spans"] == len(VALUES)
    assert sum(radar["outcomes"].values()) == len(VALUES)
    assert all(key.endswith(f"|{radar_mod.KEPT}") for key in radar["outcomes"]), "unchanged text keeps every value"
    assert radar["status_outcomes"] == {f"no_pii|{radar_mod.KEPT}": len(VALUES)}


ANONYMIZER_PAIRS = [
    {"original": "Mary Jones", "replacement": "Alex Carter"},
    {"original": "mary@example.com", "replacement": "anonymized_email1@example.com"},
    {"original": "2024-01-02", "replacement": "394-51-5987"},
    {"original": "12 Oak Street", "replacement": "9 Elm Road"},
    {"original": "Springfield", "replacement": "SynthLocation_001"},
    {"original": "Age 34", "replacement": "Age 35"},
]


def _apply(text, pairs):
    for pair in pairs:
        text = text.replace(pair["original"], pair["replacement"])
    return text


def test_radar_from_the_anonymizer_ledger(tmp_path):
    pairs = [*ANONYMIZER_PAIRS, {"original": "nurse", "replacement": "nurse"}]  # identity pair: nurse stays
    record = _record(
        _apply(TEXT, ANONYMIZER_PAIRS),
        anonymizer_status="ok",
        anonymizer_replacements=json.dumps(pairs),
        anonymizer_unmatched=0,
    )
    radar = _radar(tmp_path, [record], "anonymizer_4b")
    outcomes = radar["outcomes"]
    assert outcomes == {
        f"PERSON_NAME|{radar_mod.REGENERATED}": 1,
        f"EMAIL|{radar_mod.PLACEHOLDER}": 1,
        f"DATE|{radar_mod.REGENERATED}": 1,
        f"ADDRESS|{radar_mod.REGENERATED}": 1,
        f"CITY|{radar_mod.PLACEHOLDER}": 1,
        f"OCCUPATION|{radar_mod.KEPT}": 1,
        f"AGE|{radar_mod.REGENERATED}": 1,
    }
    assert radar["shape_verdicts"] == {
        f"PERSON_NAME|{shapes_mod.SAME_TYPE}": 1,
        f"DATE|{shapes_mod.OTHER_SHAPE}": 1,
        f"ADDRESS|{shapes_mod.SAME_TYPE}": 1,
        f"AGE|{shapes_mod.SAME_TYPE}": 1,
    }
    assert radar["looks_like"]["DATE|SSN"] == 1, "the ssn-shaped surrogate in the date slot is named"
    assert radar["looks_like"]["PERSON_NAME|PERSON_NAME"] == 1
    # The age pair names `Age 34`, a superstring of the gold `34`; the anchors recover `35` directly.
    assert radar["sources"][f"{radar_mod.REGENERATED}|{radar_mod.SOURCE_LEDGER}"] == 3
    assert radar["sources"][f"{radar_mod.REGENERATED}|{radar_mod.SOURCE_ANCHOR}"] == 1
    assert radar["capture_agreement"][radar_mod.AGREE] >= 1
    assert radar["status_outcomes"][f"ok|{radar_mod.KEPT}"] == 1
    assert radar["claimed_types"] == {}, "anonymizer pairs carry no type"
    examples = radar["examples"]
    (email_example,) = examples[f"EMAIL|{radar_mod.PLACEHOLDER}"]
    assert email_example["surrogate"] == "anonymized_email1@example.com" and email_example["value"] == "mary@example.com"
    (date_example,) = examples[f"DATE|{radar_mod.REGENERATED}|{shapes_mod.OTHER_SHAPE}"]
    assert date_example["looks_like"] == "SSN" and "394-51-5987" in date_example["context"]
    assert f"OCCUPATION|{radar_mod.KEPT}" not in examples, "kept spans are not examples"
    # Variety counters: every surrogate placed in the text, per label and outcome, with its document count.
    assert radar["surrogates"] == {
        f"PERSON_NAME|{radar_mod.REGENERATED}|Alex Carter": 1,
        f"EMAIL|{radar_mod.PLACEHOLDER}|anonymized_email1@example.com": 1,
        f"DATE|{radar_mod.REGENERATED}|394-51-5987": 1,
        f"ADDRESS|{radar_mod.REGENERATED}|9 Elm Road": 1,
        f"CITY|{radar_mod.PLACEHOLDER}|SynthLocation_001": 1,
        f"AGE|{radar_mod.REGENERATED}|35": 1,
    }
    assert radar["surrogate_docs"]["PERSON_NAME|Alex Carter"] == 1
    assert radar["relations"] == {
        f"PERSON_NAME|{radar_mod.SAME_SHAPE}": 1,
        f"DATE|{radar_mod.SAME_SHAPE}": 1,
        f"ADDRESS|{radar_mod.SAME_SHAPE}": 1,
        f"AGE|{radar_mod.SAME_SHAPE}": 1,
    }, "coarse format kept everywhere (D-D-D for the date and the ssn alike); no surrogate shares a word"
    assert radar["ledger_pairs"] == len(ANONYMIZER_PAIRS), "the identity pair is not a replacement"
    assert radar["ledger_replacements"]["Age 35"] == 1 and radar["ledger_replacements"]["Alex Carter"] == 1


def test_radar_flags_a_surrogate_that_is_another_span_of_the_same_document(tmp_path):
    pairs = [{"original": "Mary Jones", "replacement": "Springfield"}]
    record = _record(_apply(TEXT, pairs), anonymizer_status="ok", anonymizer_replacements=json.dumps(pairs), anonymizer_unmatched=0)
    radar = _radar(tmp_path, [record], "anonymizer_4b")
    assert radar["relations"][f"PERSON_NAME|{radar_mod.SAME_DOC_VALUE}"] == 1
    assert radar["outcomes"][f"CITY|{radar_mod.KEPT}"] == 1, "the city itself was never rewritten"


def test_radar_from_anchor_capture_without_a_ledger(tmp_path):
    rewritten = "Dear Grace Hopper, your account  was accessed on 2024-01-02 from a nearby place. Age 34, born 1934."
    radar = _radar(tmp_path, [_record(rewritten)], "privasis_cleaner")
    outcomes = radar["outcomes"]
    assert outcomes[f"PERSON_NAME|{radar_mod.REGENERATED}"] == 1
    assert outcomes[f"EMAIL|{radar_mod.REMOVED}"] == 1
    assert outcomes[f"DATE|{radar_mod.KEPT}"] == 1 and outcomes[f"AGE|{radar_mod.KEPT}"] == 1
    assert outcomes[f"ADDRESS|{radar_mod.AMBIGUOUS}"] == 1, "the anchors close over a prose chunk"
    assert outcomes[f"CITY|{radar_mod.AMBIGUOUS}"] == 1 and outcomes[f"OCCUPATION|{radar_mod.AMBIGUOUS}"] == 1
    assert radar["ambiguous_reasons"] == {
        f"ADDRESS|{radar_mod.RUNAWAY_CAPTURE}": 1,
        f"CITY|{radar_mod.MISSING_ANCHOR}": 1,
        f"OCCUPATION|{radar_mod.MISSING_ANCHOR}": 1,
    }
    assert radar["sources"][f"{radar_mod.REGENERATED}|{radar_mod.SOURCE_ANCHOR}"] == 1
    assert radar["capture_agreement"] == {radar_mod.ANCHOR_ONLY: 2, radar_mod.NEITHER: 3}
    (name_example,) = radar["examples"][f"PERSON_NAME|{radar_mod.REGENERATED}|{shapes_mod.SAME_TYPE}"]
    assert name_example["surrogate"] == "Grace Hopper" and name_example["source"] == radar_mod.SOURCE_ANCHOR


def test_span_slot_clips_anchors_at_the_neighbouring_spans():
    gold = [(label, TEXT.index(value), TEXT.index(value) + len(value), value) for label, value in VALUES]
    bounds = radar_mod.neighbour_bounds(gold, len(TEXT))
    by_label = {label: radar_mod.span_slot(TEXT, start, end, *bound) for (label, start, end, _), bound in zip(gold, bounds)}
    assert by_label["ADDRESS"].left == "from" and by_label["ADDRESS"].right == ","
    assert by_label["CITY"].left == "," and by_label["CITY"].right == "by a"
    assert by_label["PERSON_NAME"].left == "Dear" and by_label["PERSON_NAME"].right == ", your account"
    assert not by_label["PERSON_NAME"].at_start and not by_label["AGE"].at_end
    # Nested spans get bounds inside each other, so their anchors are empty and the capture is short_anchor.
    nested = [("ADDRESS", 0, 20, TEXT[:20]), ("BUILDING_NUMBER", 5, 9, TEXT[5:9])]
    inner = radar_mod.span_slot(TEXT, 5, 9, *radar_mod.neighbour_bounds(nested, len(TEXT))[1])
    assert inner.left == "" and inner.right == ""
    assert radar_mod.capture_span(TEXT, inner) == (None, radar_mod.SHORT_ANCHOR)


def test_capture_span_agrees_with_the_story_audit_capture():
    from src.detection_bench.blind_mia.radar_slots import capture_slot

    slot = radar_mod.Slot(placeholder="", field="", left="Dear", right=", your", at_start=False, at_end=False)
    span, status = radar_mod.capture_span(TEXT, slot)
    assert status == radar_mod.CAPTURE_OK
    assert radar_mod.trim_candidate(TEXT[span[0] : span[1]]) == capture_slot(TEXT, slot)[0] == "Mary Jones"
    twice = TEXT + " " + TEXT
    assert radar_mod.capture_span(twice, slot) == (None, radar_mod.NONUNIQUE_ANCHOR)
    assert radar_mod.capture_span("nothing here", slot) == (None, radar_mod.MISSING_ANCHOR)


def test_radar_openpipe_ledger_reports_the_claimed_type(tmp_path):
    ledger = [
        {"original": "Mary Jones", "replacement": "Ann Lee", "tag": "PERSON_NAME", "pii_type": "PERSON"},
        {"original": "mary@example.com", "replacement": "2024-05-05", "tag": "DATE", "pii_type": "DATE_TIME"},
    ]
    record = _record(_apply(TEXT, ledger), openpipe_replacements=json.dumps(ledger))
    result = evaluate_benchmark_file(_write(tmp_path, [record], scrubber="openpipe_radar"))
    radar = result["span_eval"]["radar"]
    assert radar["claimed_types"] == {"PERSON_NAME|PERSON": 1, "EMAIL|DATE_TIME": 1}
    assert radar["outcomes"][f"EMAIL|{radar_mod.REGENERATED}"] == 1 and radar["looks_like"]["EMAIL|DATE"] == 1
    assert result["span_eval"]["track_records"] == {VALUE_TRACK: 1}, "replace mode has no masks"
    claimed = bench_eval.radar_claimed_type_frame([result]).set_index("label")
    assert bool(claimed.loc["PERSON_NAME", "equivalent"]) and not bool(claimed.loc["EMAIL", "equivalent"])
    assert bench_eval.file_frame([result]).rewrite.item() is True


def test_radar_superstring_pair_is_a_flagged_source(tmp_path):
    ledger = [{"original": "Dear Mary Jones", "replacement": "Hello Alex Carter"}]
    record = _record(
        _apply(TEXT, ledger), anonymizer_status="ok", anonymizer_replacements=json.dumps(ledger), anonymizer_unmatched=0
    )
    radar = _radar(tmp_path, [record], "anonymizer_4b")
    assert radar["outcomes"][f"PERSON_NAME|{radar_mod.REGENERATED}"] == 1
    assert radar["sources"][f"{radar_mod.REGENERATED}|{radar_mod.SOURCE_LEDGER_SUPER}"] == 1


def test_radar_keeps_a_value_that_survives_anywhere(tmp_path):
    text = "Call 555-1234 or 555-1234 now."
    spans = [
        {"start": 5, "end": 13, "label": "PHONE", "value": "555-1234"},
        {"start": 17, "end": 25, "label": "PHONE", "value": "555-1234"},
    ]
    record = _record("Call 555-9999 or 555-1234 now.", spans=spans)
    record["text"] = text
    radar = _radar(tmp_path, [record], "privasis_cleaner")
    assert radar["outcomes"] == {f"PHONE|{radar_mod.KEPT}": 2}


@pytest.mark.parametrize(
    ("value", "surrogate", "label", "expected"),
    [
        ("Mary Jones", "mary  jones", "PERSON_NAME", 0.0),
        ("Mary Jones", "", "PERSON_NAME", 1.0),
        ("", "", "PERSON_NAME", 0.0),
        ("Mary Jones", "Mary Smith", "PERSON_NAME", 0.5),
        ("555-123-4567", "(555) 123 4567", "PHONE", 0.0),
        ("555-123-4567", "555-987-6543", "PHONE", 0.6),
    ],
)
def test_surrogate_distance_is_normalized_levenshtein_over_normalized_forms(value, surrogate, label, expected):
    assert radar_mod.surrogate_distance(value, surrogate, label) == pytest.approx(expected)


def test_radar_frames_and_file_frame_columns(tmp_path):
    plain = evaluate_benchmark_file(_write(tmp_path, [_record(MASKED)], scrubber="plain"))
    record = _record(
        _apply(TEXT, ANONYMIZER_PAIRS),
        anonymizer_status="ok",
        anonymizer_replacements=json.dumps(ANONYMIZER_PAIRS),
        anonymizer_unmatched=0,
    )
    anonymizer = evaluate_benchmark_file(_write(tmp_path, [record], scrubber="anonymizer_4b"))
    outcomes = bench_eval.radar_outcome_frame([plain, anonymizer])
    assert set(outcomes.scrubber) == {"anonymizer_4b"} and outcomes["count"].sum() == len(VALUES)
    shapes = bench_eval.radar_shape_frame([plain, anonymizer])
    assert set(shapes.verdict) == {shapes_mod.SAME_TYPE, shapes_mod.OTHER_SHAPE}
    assert bench_eval.radar_claimed_type_frame([plain, anonymizer]).empty
    assert len(bench_eval.radar_example_frame([anonymizer])) == 6
    frame = bench_eval.file_frame([plain, anonymizer]).set_index("scrubber")
    assert math.isnan(frame.loc["plain", "regeneration_rate"])
    # Seven spans judged: nurse kept (0.0), `Age 34` -> `Age 35` moves one of two digits (0.5, not above the
    # threshold), the other five surrogates are far from their values.
    distances = bench_eval.radar_distance_frame([plain, anonymizer])
    assert distances["count"].sum() == 7 and set(distances.scrubber) == {"anonymizer_4b"}
    assert distances.loc[distances.label == "OCCUPATION", "distance"].tolist() == [0.0]
    assert distances.loc[distances.label == "AGE", "distance"].tolist() == [0.5]
    assert frame.loc["anonymizer_4b", "regeneration_rate"] == pytest.approx(5 / 7)
    assert frame.loc["anonymizer_4b", "spans_judged"] == 7
    strict = bench_eval.file_frame([anonymizer], radar_threshold=0.4).iloc[0]
    assert strict["regeneration_rate"] == pytest.approx(6 / 7), "the threshold is applied at read time"
    summary = bench_eval.radar_summary(anonymizer["span_eval"]["radar"])
    assert summary == {"n": 7, "judged": 7, "regeneration_rate": pytest.approx(5 / 7), "categorical_share": 0.0}


def test_radar_summary_takes_a_per_label_threshold(tmp_path):
    record = _record(
        _apply(TEXT, ANONYMIZER_PAIRS),
        anonymizer_status="ok",
        anonymizer_replacements=json.dumps(ANONYMIZER_PAIRS),
        anonymizer_unmatched=0,
    )
    anonymizer = evaluate_benchmark_file(_write(tmp_path, [record], scrubber="anonymizer_4b"))
    # AGE (`34` -> `35`, distance 0.5) is judged changed-or-not, OCCUPATION (kept, 0.0) too, every other kind at 0.9.
    threshold_by_label = {"AGE": bench_eval.CHANGED_OR_NOT_THRESHOLD, "OCCUPATION": bench_eval.CHANGED_OR_NOT_THRESHOLD}
    summary = bench_eval.radar_summary(
        anonymizer["span_eval"]["radar"], threshold=lambda label: threshold_by_label.get(label, 0.9)
    )
    assert summary["judged"] == 7 and summary["categorical_share"] == pytest.approx(2 / 7)
    distances = bench_eval.radar_distance_frame([anonymizer]).set_index("label").distance
    far = sum(distances.drop(["AGE", "OCCUPATION"]) > 0.9)
    assert summary["regeneration_rate"] == pytest.approx((far + 1) / 7), "AGE changed, OCCUPATION kept"

    def resolver(benchmark: str, label: str) -> float:
        assert benchmark == "nemotron_test"
        return threshold_by_label.get(label, 0.9)

    row = bench_eval.file_frame([anonymizer], radar_threshold=resolver).iloc[0]
    assert row["regeneration_rate"] == pytest.approx((far + 1) / 7) and row["categorical_share"] == pytest.approx(2 / 7)


def test_rewriter_type_accuracy_is_nan_even_when_it_emits_a_literal_mask(tmp_path):
    # An anonymizer that writes a `[MASKED_*]` token into otherwise unchanged prose aligns like a masker, but a
    # rewriter has no label vocabulary: the headline column must stay NaN by construction.
    literal_mask = TEXT.replace("Mary Jones", "[MASKED_PERSON]")
    record = _record(literal_mask, anonymizer_status="ok", anonymizer_replacements="[]", anonymizer_unmatched=0)
    row = file_frame([evaluate_benchmark_file(_write(tmp_path, [record], scrubber="anonymizer_4b"))]).iloc[0]
    assert row["n_masks"] == 1 and row["masks_matched"] == 1
    assert math.isnan(row["type_accuracy"])
    masker = file_frame([evaluate_benchmark_file(_write(tmp_path, [_record(literal_mask)], scrubber="toy"))]).iloc[0]
    assert masker["type_accuracy"] == 1.0


def test_anonymizer_frames_keep_their_columns_when_empty(tmp_path):
    plain = evaluate_benchmark_file(_write(tmp_path, [_record(MASKED)], scrubber="plain"))
    for builder in (
        bench_eval.anonymizer_status_frame,
        bench_eval.anonymizer_pairs_frame,
        bench_eval.replacement_outcome_frame,
    ):
        frame = builder([plain])
        assert frame.empty and "scrubber" in frame.columns, builder.__name__


def test_stale_eval_version_cache_is_ignored(tmp_path):
    path = _write(tmp_path, [_record(MASKED)])
    cache_dir = tmp_path / "cache"
    evaluate_or_load(path, cache_dir=cache_dir)
    cache_path = bench_eval.cache_path_for(path, cache_dir)
    payload = json.loads(cache_path.read_text())
    payload["eval_version"] = bench_eval.EVAL_VERSION - 1
    cache_path.write_text(json.dumps(payload))
    assert load_cached(path, cache_dir=cache_dir) is None


def test_evaluate_or_load_many_reads_hits_here_and_scores_the_rest(tmp_path, monkeypatch):
    cached_path = _write(tmp_path, [_record(MASKED)])
    stale_path = _write(tmp_path, [_record(MASKED, sample_id="b:2")], scrubber="other")
    cache_dir = tmp_path / "cache"
    first = evaluate_or_load(cached_path, cache_dir=cache_dir)
    many = bench_eval.evaluate_or_load_many([cached_path, stale_path], workers=2, cache_dir=cache_dir)
    assert many[0] == first
    assert many[1] == load_cached(stale_path, cache_dir=cache_dir), "the stale file was scored and cached"
    monkeypatch.setattr(bench_eval, "evaluate_benchmark_file", lambda *args, **kwargs: pytest.fail("recomputed a hit"))
    assert bench_eval.evaluate_or_load_many([cached_path, stale_path], workers=2, cache_dir=cache_dir) == many
    assert bench_eval.evaluate_or_load_many([], workers=2, cache_dir=cache_dir) == []


# --- Relaxed recall: a gold span is a hit once one identifying unit of it is removed ------------------------


def test_aligned_track_relaxed_recall_counts_every_span_with_a_unit_removed(tmp_path):
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(MASKED)]))["span_eval"]
    # The date / city / nurse / age are untouched (`missed`) on every track; since EVAL_VERSION 17 the two sets are
    # the same by construction.
    assert span_eval[bench_eval.UNTOUCHED_KEY] == {
        f"{track}|{label}": 1
        for track in (ALIGNED_TRACK, VALUE_TRACK, PRIMARY_TRACK)
        for label in ("DATE", "CITY", "OCCUPATION", "AGE")
    }
    recall = track_recall(span_eval, PRIMARY_TRACK)
    assert recall[bench_eval.RECALL_STRICT] == pytest.approx(3 / 7)
    assert recall[bench_eval.RECALL_LENIENT] == recall[bench_eval.RECALL_RELAXED] == pytest.approx(3 / 7)
    assert recall[bench_eval.TOUCHED] == 3 and recall[bench_eval.UNTOUCHED] == 4
    # Only the surname masked: the name is `partial`, a strict miss and a relaxed hit.
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(TEXT.replace("Jones", "[MASKED_PERSON]"))]))["span_eval"]
    by_label = recall_by_label(span_eval, PRIMARY_TRACK)
    assert by_label["PERSON_NAME"][bench_eval.RECALL_STRICT] == 0.0
    assert by_label["PERSON_NAME"][bench_eval.RECALL_RELAXED] == 1.0 and by_label["PERSON_NAME"][bench_eval.TOUCHED] == 1


def test_a_re_cased_value_is_missed_and_untouched(tmp_path):
    # `MARY JONES` still names the person and the regrouped age digits are not a numeric kind: the name is missed on
    # both readings (nothing identifying went away), the age is gone for the search.
    scrubbed = (
        "Dear MARY JONES, your account mary@example.com was accessed on 2024-01-02 from 12 Oak Street, "
        "Springfield by a nurse. Age 3 4, born 1934."
    )
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))["span_eval"]
    assert span_eval["track_records"] == {VALUE_TRACK: 1}
    value = _outcomes(span_eval, VALUE_TRACK)
    assert value["PERSON_NAME"] == {MISSED: 1}, "the search is case-insensitive"
    assert value["AGE"] == {FULL: 1}, "AGE is not a numeric kind, so the regrouped digits are gone for the search"
    untouched = bench_eval.untouched_counts(span_eval, PRIMARY_TRACK)
    assert untouched == {"PERSON_NAME": 1, "EMAIL": 1, "DATE": 1, "ADDRESS": 1, "CITY": 1, "OCCUPATION": 1}
    recall = track_recall(span_eval, PRIMARY_TRACK)
    assert recall[bench_eval.RECALL_STRICT] == recall[bench_eval.RECALL_RELAXED] == pytest.approx(1 / 7)
    assert span_eval[bench_eval.TOKEN_CONFUSION_KEY] == {}, "a re-cased word is no change for the word diff either"


def test_regrouped_phone_is_missed_on_both_readings_but_altered_on_the_token_level(tmp_path):
    text = "Call 555-123-4567 today."
    spans = [{"start": 5, "end": 17, "label": "PHONE", "value": "555-123-4567"}]
    record = {**_record("Call 5551234567 today.", spans=spans), "text": text}
    span_eval = evaluate_benchmark_file(_write(tmp_path, [record]))["span_eval"]
    assert _outcomes(span_eval, PRIMARY_TRACK) == {"PHONE": {MISSED: 1}}, "the digit body survives whole"
    assert span_eval[bench_eval.UNTOUCHED_KEY] == {f"{VALUE_TRACK}|PHONE": 1, f"{PRIMARY_TRACK}|PHONE": 1}
    assert track_recall(span_eval, PRIMARY_TRACK)[bench_eval.RECALL_RELAXED] == 0.0
    # The word diff replaced all three digit groups: the token level reads the edit, the span level the disclosure.
    assert span_eval[bench_eval.TOKEN_OUTCOMES_KEY] == {f"PHONE|{MISSED}|{bench_eval.TOKEN_MASKED}": 3}
    assert bench_eval.token_prf(span_eval)["recall"] == 1.0


def test_untouched_counts_fall_back_to_missed_for_older_caches():
    span_eval = {"span_outcomes": {f"{PRIMARY_TRACK}|PERSON_NAME|{MISSED}": 2, f"{PRIMARY_TRACK}|EMAIL|{FULL}": 1}}
    assert bench_eval.untouched_counts(span_eval, PRIMARY_TRACK) == {"PERSON_NAME": 2, "EMAIL": 0}
    assert track_recall(span_eval, PRIMARY_TRACK)[bench_eval.RECALL_RELAXED] == pytest.approx(1 / 3)


def test_detection_prf_and_file_frame_follow_one_mode(tmp_path):
    # `MASKED` plus a mask over `Age 34` for the gold `34`: four masks, one of them spilling onto the clean `Age`.
    spilled = MASKED.replace("Age 34", "[MASKED_AGE]")
    result = evaluate_benchmark_file(_write(tmp_path, [_record(spilled)], scrubber="presidio_t07"))
    span_eval = result["span_eval"]
    strict, relaxed = detection_prf(span_eval), detection_prf(span_eval, mode=bench_eval.RELAXED)
    assert (strict["tp"], strict["fp"], strict["spills"]) == (3, 1, 1)
    assert strict["precision"] == 0.75 and strict["recall"] == pytest.approx(4 / 7)
    assert strict["f1"] == pytest.approx(24 / 37)
    assert (relaxed["tp"], relaxed["fp"], relaxed["spills"]) == (4, 0, 1)
    assert relaxed["precision"] == 1.0 and relaxed["recall"] == pytest.approx(4 / 7)
    assert relaxed["f1"] == pytest.approx(8 / 11)
    for prf in (strict, relaxed):  # both readings always reported
        assert prf[bench_eval.PRECISION_STRICT] == 0.75 and prf[bench_eval.PRECISION_RELAXED] == 1.0
        assert prf[bench_eval.RECALL_STRICT] == pytest.approx(4 / 7)
        assert prf[bench_eval.RECALL_RELAXED] == pytest.approx(4 / 7)
        assert prf[bench_eval.F1_STRICT] == pytest.approx(24 / 37) and prf[bench_eval.F1_RELAXED] == pytest.approx(8 / 11)
    assert (strict["mode"], relaxed["mode"]) == (bench_eval.STRICT, bench_eval.RELAXED)
    row = file_frame([result]).iloc[0]
    assert row["mode"] == bench_eval.STRICT and row["precision"] == 0.75 and row["spills"] == 1
    assert row["recall"] == pytest.approx(4 / 7) and row["f1"] == pytest.approx(24 / 37)
    assert row["token_precision"] == pytest.approx(8 / 9) and row["token_recall"] == pytest.approx(4 / 7)
    assert row[bench_eval.TOKEN_STRICT] == pytest.approx(4 / 7) and row[bench_eval.TOKEN_RELAXED] == pytest.approx(4 / 7)
    # `Age` is three token characters under the age mask, the space between it and `34` none.
    assert row["char_precision"] == pytest.approx(34 / 37) and row["char_recall"] == pytest.approx(34 / 60)
    assert row[bench_eval.CHAR_STRICT] == row[bench_eval.CHAR_RELAXED] == pytest.approx(34 / 60)
    assert (row["gold_chars"], row["char_tp"], row["char_fp"]) == (60, 34, 3)
    assert row["char_source"] == bench_eval.TOKENS_FROM_MASKS
    relaxed_row = file_frame([result], mode=bench_eval.RELAXED).iloc[0]
    assert relaxed_row["mode"] == bench_eval.RELAXED and relaxed_row["precision"] == 1.0
    assert relaxed_row["recall"] == pytest.approx(4 / 7) and relaxed_row["token_recall"] == pytest.approx(4 / 7)
    assert relaxed_row["char_recall"] == pytest.approx(34 / 60) and relaxed_row["char_f1"] == row["char_f1"]
    assert relaxed_row["char_precision"] == row["char_precision"], "character precision has no mode"
    with pytest.raises(ValueError, match="mode must be one of"):
        detection_prf(span_eval, mode="lenient")
    with pytest.raises(ValueError, match="mode must be one of"):
        bench_eval.char_prf(span_eval, mode="lenient")
    with pytest.raises(ValueError, match="mode must be one of"):
        bench_eval.token_prf(span_eval, mode=bench_eval.RECALL_STRICT)


# --- Token-level reading (EVAL_VERSION 14, coverage states EVAL_VERSION 15, the edit alone EVAL_VERSION 17) -----


def test_token_level_counts_every_word_token_once(tmp_path):
    # 26 `\w+` tokens, 14 of them under the seven gold spans. The masks cover the name (2 tokens), the e-mail (3)
    # and `Oak Street` (2 of the address's 3), so 7 masked tokens, all PII: no token-level false positive. The
    # address's `12` stays uncovered; the span is still `full` (see the units), the token is still unmasked.
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(MASKED)]))["span_eval"]
    assert span_eval[bench_eval.TOKENS_KEY] == 26
    assert span_eval[bench_eval.TOKEN_CONFUSION_KEY] == {
        "PERSON|PERSON_NAME": 2,
        "EMAIL_ADDRESS|EMAIL": 3,
        "LOCATION|ADDRESS": 2,
    }
    masked, unmasked = bench_eval.TOKEN_MASKED, bench_eval.TOKEN_UNMASKED
    assert span_eval[bench_eval.TOKEN_OUTCOMES_KEY] == {
        f"PERSON_NAME|{FULL}|{masked}": 2,
        f"EMAIL|{FULL}|{masked}": 3,
        f"ADDRESS|{FULL}|{masked}": 2,
        f"ADDRESS|{FULL}|{unmasked}": 1,
        f"DATE|{MISSED}|{unmasked}": 3,
        f"CITY|{MISSED}|{unmasked}": 1,
        f"OCCUPATION|{MISSED}|{unmasked}": 1,
        f"AGE|{MISSED}|{unmasked}": 1,
    }
    counts = bench_eval.token_counts(span_eval)
    assert counts == {
        bench_eval.TOKENS_KEY: 26,
        "pii_tokens": 14,
        bench_eval.TOKEN_STRICT: 7,
        bench_eval.TOKEN_RELAXED: 7,
        "tp": 7,
        "fp": 0,
        "ignored": 0,
    }
    strict = bench_eval.token_prf(span_eval)
    assert strict["precision"] == 1.0 and strict["recall"] == pytest.approx(7 / 14) and strict["fn"] == 7
    assert strict["source"] == bench_eval.TOKENS_FROM_MASKS
    relaxed = bench_eval.token_prf(span_eval, mode=bench_eval.RELAXED)
    assert relaxed["recall"] == pytest.approx(7 / 14) and relaxed["fn"] == 7
    assert strict[bench_eval.TOKEN_RELAXED] == relaxed[bench_eval.TOKEN_RELAXED], "both token recalls always reported"
    # The span-level strict recall of the same file is 3 / 7; the token level does not read the span verdict.
    assert detection_prf(span_eval)["recall_strict"] == pytest.approx(3 / 7)
    by_label = bench_eval.token_recall_by_label(span_eval)
    assert by_label["ADDRESS"]["n"] == 3 and by_label["ADDRESS"][f"{bench_eval.TOKEN_STRICT}_recall"] == pytest.approx(2 / 3)
    assert by_label["ADDRESS"][f"{bench_eval.TOKEN_RELAXED}_recall"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="mode must be one of"):
        bench_eval.token_prf(span_eval, mode="lenient")


def test_token_level_charges_every_masked_prose_word(tmp_path):
    # One mask over three prose words: one span-level false positive, three token-level ones.
    scrubbed = TEXT.replace("Mary Jones", "[MASKED_PERSON]").replace("was accessed on", "[MASKED_PERSON]")
    result = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))
    span_eval = result["span_eval"]
    assert detection_prf(span_eval)["fp"] == 1 and detection_prf(span_eval)["tp"] == 1
    assert span_eval[bench_eval.TOKEN_CONFUSION_KEY] == {"PERSON|PERSON_NAME": 2, "PERSON|NONE": 3}
    tokens = bench_eval.token_prf(span_eval)
    assert (tokens["tp"], tokens["fp"]) == (2, 3) and tokens["precision"] == pytest.approx(2 / 5)
    row = file_frame([result]).iloc[0]
    assert (row["token_tp"], row["token_fp"], row["token_fn"]) == (2, 3, 12)
    assert row["token_precision"] == pytest.approx(2 / 5) and row["token_recall"] == pytest.approx(2 / 14)
    assert row["token_source"] == bench_eval.TOKENS_FROM_MASKS
    assert row[bench_eval.TOKEN_STRICT] == row[bench_eval.TOKEN_RELAXED] == pytest.approx(2 / 14)


def test_token_level_reads_each_token_on_its_own(tmp_path):
    # `Mary` and `Jones` masked as two tokens with the space between them untouched: both units are covered whole,
    # so the span is `full` (the space is no unit) and both tokens are strict hits.
    scrubbed = TEXT.replace("Mary Jones", "[MASKED_PERSON] [MASKED_PERSON]")
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))["span_eval"]
    assert _outcomes(span_eval, ALIGNED_TRACK)["PERSON_NAME"] == {FULL: 1}
    assert span_eval[bench_eval.TOKEN_OUTCOMES_KEY][f"PERSON_NAME|{FULL}|{bench_eval.TOKEN_MASKED}"] == 2
    # Only the surname masked: the span is `partial`, and the masked token is a hit in both token readings -- the
    # span verdict no longer gates the token level.
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(TEXT.replace("Jones", "[MASKED_PERSON]"))]))["span_eval"]
    assert _outcomes(span_eval, ALIGNED_TRACK)["PERSON_NAME"] == {PARTIAL: 1}
    counts = bench_eval.token_counts(span_eval)
    assert (counts[bench_eval.TOKEN_STRICT], counts[bench_eval.TOKEN_RELAXED]) == (1, 1)
    assert span_eval[bench_eval.TOKEN_OUTCOMES_KEY] == {
        f"PERSON_NAME|{PARTIAL}|{bench_eval.TOKEN_MASKED}": 1,
        f"PERSON_NAME|{PARTIAL}|{bench_eval.TOKEN_UNMASKED}": 1,
        **{
            f"{label}|{MISSED}|{bench_eval.TOKEN_UNMASKED}": n
            for label, n in (("EMAIL", 3), ("DATE", 3), ("ADDRESS", 3), ("CITY", 1), ("OCCUPATION", 1), ("AGE", 1))
        },
    }


def test_token_level_for_a_rewriter_follows_the_word_diff(tmp_path):
    # `Mary Jones` -> `Alex Carter` changes both name tokens; `accessed` -> `opened` changes one prose token; the
    # punctuation edit changes no token. The inserted `Smith` is no source token and is not counted.
    rewritten = TEXT.replace("Mary Jones", "Alex Carter Smith").replace("accessed", "opened").replace(",", ";")
    result = evaluate_benchmark_file(_write(tmp_path, [_record(rewritten)], scrubber="privasis_cleaner"))
    span_eval = result["span_eval"]
    assert span_eval[bench_eval.TOKEN_CONFUSION_KEY] == {f"{WORD_LABEL}|PERSON_NAME": 2, f"{WORD_LABEL}|NONE": 1}
    tokens = bench_eval.token_prf(span_eval)
    assert tokens["source"] == bench_eval.TOKENS_FROM_DIFF and tokens["precision"] == pytest.approx(2 / 3)
    assert tokens["recall"] == pytest.approx(2 / 14)
    # A surrogate that keeps the first name changes one token of two: a `partial` span, one token hit of two.
    rewritten = TEXT.replace("Mary Jones", "Mary Carter")
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(rewritten)], scrubber="privasis_cleaner"))["span_eval"]
    counts = bench_eval.token_counts(span_eval)
    assert (counts[bench_eval.TOKEN_STRICT], counts[bench_eval.TOKEN_RELAXED]) == (1, 1)
    assert _outcomes(span_eval, VALUE_TRACK)["PERSON_NAME"] == {PARTIAL: 1}, "the value track sees the surviving token too"
    # A surrogate that keeps the `com` of the value: the span is `full` (the local part, its one identifying unit,
    # is gone) while the token level reads the edit -- two tokens of three changed, `com` uncovered (EVAL_VERSION 17
    # undoes the pseudo-masks of 16, which had covered the whole span).
    rewritten = TEXT.replace("mary@example.com", "anna@icloud.com")
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(rewritten)], scrubber="privasis_cleaner"))["span_eval"]
    assert _outcomes(span_eval, VALUE_TRACK)["EMAIL"] == {FULL: 1}
    assert span_eval[bench_eval.TOKEN_CONFUSION_KEY] == {f"{WORD_LABEL}|EMAIL": 2}
    assert span_eval[bench_eval.TOKEN_OUTCOMES_KEY][f"EMAIL|{FULL}|{bench_eval.TOKEN_MASKED}"] == 2
    assert span_eval[bench_eval.TOKEN_OUTCOMES_KEY][f"EMAIL|{FULL}|{bench_eval.TOKEN_UNMASKED}"] == 1
    counts = bench_eval.token_counts(span_eval)
    assert (counts[bench_eval.TOKEN_STRICT], counts[bench_eval.TOKEN_RELAXED], counts["tp"], counts["fp"]) == (2, 2, 2, 0)
    assert span_eval[bench_eval.WORD_CHARS_KEY] == {f"{WORD_LABEL}|EMAIL": 11}, "`mary` and `example`, not `com`"
    assert span_eval[bench_eval.CHAR_FULL_KEY]["EMAIL"] == span_eval[bench_eval.CHAR_REMOVED_KEY]["EMAIL"] == 11
    assert bench_eval.token_prf(span_eval)["recall"] == pytest.approx(2 / 14)


def test_token_prf_is_nan_on_a_cache_without_token_data(tmp_path):
    span_eval = dict(evaluate_benchmark_file(_write(tmp_path, [_record(MASKED)]))["span_eval"])
    for key in (bench_eval.TOKEN_OUTCOMES_KEY, bench_eval.TOKEN_CONFUSION_KEY, bench_eval.TOKENS_KEY):
        span_eval.pop(key)
    tokens = bench_eval.token_prf(span_eval)
    assert bench_eval.token_counts(span_eval) is None and tokens["source"] is None
    assert math.isnan(tokens["precision"]) and math.isnan(tokens["recall"]) and math.isnan(tokens["f1"])
    assert bench_eval.token_recall_by_label(span_eval) == {}


def test_blank_precision_empties_every_precision_side_column(tmp_path):
    result = evaluate_benchmark_file(_write(tmp_path, [_record(MASKED)], benchmark="privasis_zero_hard"))
    scored = file_frame([result]).iloc[0]
    row = bench_eval.blank_precision(file_frame([result])).iloc[0]
    assert scored["token_precision"] == 1.0 and math.isnan(row["token_precision"]) and math.isnan(row["token_f1"])
    assert not isinstance(row["token_source"], str), "the source column is blanked with the numbers"
    assert row["token_recall"] == scored["token_recall"] and row["token_fn"] == scored["token_fn"], (
        "recall-side token numbers stay"
    )
    for column in (bench_eval.PRECISION_STRICT, bench_eval.PRECISION_RELAXED, bench_eval.F1_STRICT, "spills",
                   "char_precision", "char_f1", "char_tp", "char_fp"):
        assert not math.isnan(scored[column]) and math.isnan(row[column]), column
    assert not isinstance(row["char_source"], str)
    for column in ("char_recall", bench_eval.CHAR_STRICT, bench_eval.CHAR_RELAXED, "gold_chars"):
        assert not math.isnan(scored[column]) and row[column] == scored[column], f"{column}: the recall side stays"


# --- Strict / relaxed: containment on the precision side, coverage on the token side (EVAL_VERSION 15) ----------


def test_a_mask_that_spills_onto_context_is_a_strict_false_positive(tmp_path):
    # `Age 34` masked for the gold `34`: the mask overlaps the gold (a relaxed hit) but also covers the clean token
    # `Age`, so it spills and is a strict false positive; on the token level `Age` is one masked non-PII token.
    scrubbed = TEXT.replace("Age 34", "[MASKED_AGE]")
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))["span_eval"]
    assert _outcomes(span_eval, ALIGNED_TRACK)["AGE"] == {FULL: 1}
    assert span_eval["mask_confusion"] == {"AGE|AGE": 1}
    assert span_eval[bench_eval.MASK_SPILL_KEY] == {"AGE|AGE": 1}
    strict, relaxed = detection_prf(span_eval), detection_prf(span_eval, mode=bench_eval.RELAXED)
    assert (strict["tp"], strict["fp"], strict["spills"], strict["precision"]) == (0, 1, 1, 0.0)
    assert (relaxed["tp"], relaxed["fp"], relaxed["spills"], relaxed["precision"]) == (1, 0, 1, 1.0)
    assert strict["f1"] == 0.0 and relaxed["f1"] == pytest.approx(1 / 4)
    assert span_eval[bench_eval.TOKEN_CONFUSION_KEY] == {"AGE|AGE": 1, "AGE|NONE": 1}
    assert bench_eval.token_prf(span_eval)["precision"] == pytest.approx(1 / 2)
    assert span_eval[bench_eval.MASK_CHARS_KEY] == {"AGE|AGE": 2, "AGE|NONE": 3}, "`Age`; the space is no token"
    chars = bench_eval.char_prf(span_eval)
    assert chars["precision"] == pytest.approx(2 / 5) and chars["recall"] == pytest.approx(2 / 60)
    assert precision_by_mask_label(span_eval)["AGE"] == {"tp": 0, "fp": 1, "spills": 1, "precision": 0.0}
    assert precision_by_mask_label(span_eval, mode=bench_eval.RELAXED)["AGE"] == {
        "tp": 1, "fp": 0, "spills": 1, "precision": 1.0,
    }
    spill_examples = span_eval["examples"][f"{ALIGNED_TRACK}|AGE|{bench_eval.SPILL}"]
    assert [example["value"] for example in spill_examples] == ["Age 34"]


def test_one_mask_over_adjacent_gold_fragments_is_contained(tmp_path):
    # The address and the city are two gold spans separated by `, `; one mask over both touches no clean token.
    scrubbed = TEXT.replace("12 Oak Street, Springfield", "[MASKED_LOCATION]")
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))["span_eval"]
    assert span_eval["mask_confusion"] == {"LOCATION|ADDRESS": 1} and span_eval[bench_eval.MASK_SPILL_KEY] == {}
    prf = detection_prf(span_eval)
    assert prf["precision"] == prf[bench_eval.PRECISION_RELAXED] == 1.0 and prf["recall"] == pytest.approx(2 / 7)
    assert span_eval[bench_eval.MASK_CHARS_KEY] == {"LOCATION|ADDRESS": 11, "LOCATION|CITY": 11}
    assert bench_eval.char_prf(span_eval)["precision"] == 1.0, "the `, ` between the fragments is no token"
    outcomes = span_eval[bench_eval.TOKEN_OUTCOMES_KEY]
    assert outcomes[f"ADDRESS|{FULL}|{bench_eval.TOKEN_MASKED}"] == 3
    assert outcomes[f"CITY|{FULL}|{bench_eval.TOKEN_MASKED}"] == 1


def test_ledger_occurrence_spills_only_through_changed_words(tmp_path):
    # The pair's original covers `Dear` too. Rewritten away, `Dear` is a clean word the rewrite changed: the
    # occurrence spills (a strict false positive) and the word diff charges the token. Kept, nothing spills.
    def ledger_record(original, replacement):
        pairs = [{"original": original, "replacement": replacement}]
        return _record(
            TEXT.replace(original, replacement),
            anonymizer_status="ok",
            anonymizer_replacements=json.dumps(pairs),
            anonymizer_unmatched=0,
        )

    spilled = evaluate_benchmark_file(
        _write(tmp_path, [ledger_record("Dear Mary Jones", "Hello Alex Carter")], scrubber="anonymizer_4b")
    )["span_eval"]
    assert spilled["ledger_confusion"] == {f"{REPLACEMENT_LABEL}|PERSON_NAME": 1}
    assert spilled[bench_eval.LEDGER_SPILL_KEY] == {f"{REPLACEMENT_LABEL}|PERSON_NAME": 1}
    strict, relaxed = detection_prf(spilled), detection_prf(spilled, mode=bench_eval.RELAXED)
    assert strict["precision_source"] == PRECISION_FROM_REPLACEMENTS
    assert strict["precision"] == 0.0 and relaxed["precision"] == 1.0
    assert spilled[bench_eval.TOKEN_CONFUSION_KEY] == {f"{WORD_LABEL}|PERSON_NAME": 2, f"{WORD_LABEL}|NONE": 1}
    assert spilled[bench_eval.WORD_CHARS_KEY] == {f"{WORD_LABEL}|PERSON_NAME": 9, f"{WORD_LABEL}|NONE": 4}, (
        "the two name tokens and `Dear` as changed words"
    )
    chars = bench_eval.char_prf(spilled)
    assert chars["source"] == bench_eval.TOKENS_FROM_DIFF and chars["precision"] == pytest.approx(9 / 13)
    assert chars["recall"] == pytest.approx(9 / 60)
    kept = evaluate_benchmark_file(
        _write(tmp_path, [ledger_record("Dear Mary Jones", "Dear Alex Carter")], scrubber="anonymizer_4b")
    )["span_eval"]
    assert kept["ledger_confusion"] == {f"{REPLACEMENT_LABEL}|PERSON_NAME": 1}
    assert kept[bench_eval.LEDGER_SPILL_KEY] == {}
    assert detection_prf(kept)["precision"] == detection_prf(kept, mode=bench_eval.RELAXED)["precision"] == 1.0


def test_a_half_covered_token_is_partial_and_counts_only_in_relaxed(tmp_path):
    # The mask covers `field` of `Springfield`: a partial span on the aligned track, a partially covered token.
    scrubbed = TEXT.replace("Springfield", "Spring[MASKED_LOCATION]")
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))["span_eval"]
    assert _outcomes(span_eval, ALIGNED_TRACK)["CITY"] == {PARTIAL: 1}
    assert span_eval[bench_eval.TOKEN_OUTCOMES_KEY][f"CITY|{PARTIAL}|{bench_eval.TOKEN_PARTIAL}"] == 1
    assert span_eval[bench_eval.TOKEN_CONFUSION_KEY] == {"LOCATION|CITY": 1}
    counts = bench_eval.token_counts(span_eval)
    assert (counts[bench_eval.TOKEN_STRICT], counts[bench_eval.TOKEN_RELAXED], counts["tp"], counts["fp"]) == (
        0, 1, 1, 0,
    )
    assert bench_eval.token_prf(span_eval)["recall"] == 0.0
    assert bench_eval.token_prf(span_eval, mode=bench_eval.RELAXED)["recall"] == pytest.approx(1 / 14)
    assert bench_eval.token_recall_by_label(span_eval)["CITY"] == {
        "n": 1,
        bench_eval.TOKEN_STRICT: 0,
        bench_eval.TOKEN_RELAXED: 1,
        f"{bench_eval.TOKEN_STRICT}_recall": 0.0,
        f"{bench_eval.TOKEN_RELAXED}_recall": 1.0,
    }
    assert span_eval[bench_eval.MASK_SPILL_KEY] == {} and detection_prf(span_eval)["precision"] == 1.0
    assert span_eval[bench_eval.MASK_CHARS_KEY] == {"LOCATION|CITY": 5}
    assert bench_eval.char_recall(span_eval) == 0.0, "strict: the half-covered token credits no character"
    assert bench_eval.char_recall(span_eval, mode=bench_eval.RELAXED) == pytest.approx(5 / 60)


def test_character_level_on_the_value_track_credits_the_changed_words(tmp_path):
    # A rewriter changed half the name: the value track calls the span partial, and both character readings credit
    # the four characters of the changed word -- the span verdict plays no part on the character level.
    rewritten = TEXT.replace("Mary", "Anna")
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(rewritten)], scrubber="privasis_cleaner"))["span_eval"]
    assert _outcomes(span_eval, VALUE_TRACK)["PERSON_NAME"] == {PARTIAL: 1}
    assert span_eval[bench_eval.CHAR_FULL_KEY]["PERSON_NAME"] == 4
    assert span_eval[bench_eval.CHAR_REMOVED_KEY]["PERSON_NAME"] == 4
    assert sum(span_eval[bench_eval.CHAR_GOLD_KEY].values()) == 60
    chars = bench_eval.char_prf(span_eval)
    assert chars["source"] == bench_eval.TOKENS_FROM_DIFF and chars["precision"] == 1.0, "`Mary` lies on gold"
    assert chars["recall"] == pytest.approx(4 / 60) and chars["f1"] == pytest.approx(1 / 8)
    assert chars[bench_eval.CHAR_RELAXED] == pytest.approx(4 / 60)
    assert bench_eval.char_recall(span_eval, mode=bench_eval.RELAXED) == pytest.approx(4 / 60)
    assert bench_eval.char_recall_by_label(span_eval)["PERSON_NAME"] == {
        "n": 9,
        bench_eval.CHAR_STRICT: 4,
        bench_eval.CHAR_RELAXED: 4,
        f"{bench_eval.CHAR_STRICT}_recall": pytest.approx(4 / 9),
        f"{bench_eval.CHAR_RELAXED}_recall": pytest.approx(4 / 9),
    }


def test_old_caches_without_spill_or_char_keys_degrade_gracefully(tmp_path):
    result = evaluate_benchmark_file(_write(tmp_path, [_record(TEXT.replace("Age 34", "[MASKED_AGE]"))]))
    span_eval = dict(result["span_eval"])
    for key in (
        bench_eval.MASK_SPILL_KEY,
        bench_eval.LEDGER_SPILL_KEY,
        bench_eval.MASK_CHARS_KEY,
        bench_eval.WORD_CHARS_KEY,
        bench_eval.CHAR_GOLD_KEY,
        bench_eval.CHAR_FULL_KEY,
        bench_eval.CHAR_REMOVED_KEY,
    ):
        span_eval.pop(key)
    strict = detection_prf(span_eval)
    assert strict["precision"] == strict[bench_eval.PRECISION_RELAXED] == 1.0 and strict["spills"] == 0
    chars = bench_eval.char_prf(span_eval)
    assert chars["source"] is None and all(
        math.isnan(chars[name]) for name in ("precision", "recall", "f1", bench_eval.CHAR_STRICT, bench_eval.CHAR_RELAXED)
    )
    assert math.isnan(bench_eval.char_recall(span_eval)) and bench_eval.char_recall_by_label(span_eval) == {}
    row = file_frame([{**result, "span_eval": span_eval}]).iloc[0]
    assert math.isnan(row["char_precision"]) and math.isnan(row["char_recall"]) and row["char_source"] is None
    # A cache from before EVAL_VERSION 16 has the covered characters but not those of the fully removed spans: the
    # relaxed reading still comes out, the strict one is NaN.
    v15 = dict(result["span_eval"])
    v15.pop(bench_eval.CHAR_FULL_KEY)
    assert math.isnan(bench_eval.char_recall(v15))
    assert bench_eval.char_recall(v15, mode=bench_eval.RELAXED) == pytest.approx(2 / 60)
    assert math.isnan(bench_eval.char_recall_by_label(v15)["AGE"][bench_eval.CHAR_STRICT])
    assert bench_eval.char_recall_by_label(v15)["AGE"][f"{bench_eval.CHAR_RELAXED}_recall"] == 1.0
    # A two-state token cache (`masked` / `unmasked` only) still reads: every masked token is a relaxed hit.
    two_state = {
        bench_eval.TOKEN_OUTCOMES_KEY: {
            f"PERSON_NAME|{FULL}|{bench_eval.TOKEN_MASKED}": 2,
            f"ADDRESS|{PARTIAL}|{bench_eval.TOKEN_UNMASKED}": 1,
        },
        bench_eval.TOKEN_CONFUSION_KEY: {},
        bench_eval.TOKENS_KEY: 3,
    }
    counts = bench_eval.token_counts(two_state)
    assert (counts[bench_eval.TOKEN_STRICT], counts[bench_eval.TOKEN_RELAXED], counts["pii_tokens"]) == (2, 2, 3)


# --- Value track: the span level reads the disclosure, the token level the edit (EVAL_VERSION 17) ----------------


def test_a_value_surviving_in_another_mention_is_missed_on_the_span_level_and_altered_on_the_token_level(tmp_path):
    # The first mention is rewritten, the second survives verbatim: the value track calls both spans missed (one
    # outcome per value), while the token and character levels see the two rewritten words of the first mention
    # (9 of the mention's characters: the space between the words is no token).
    text = "Mary Jones met Mary Jones."
    spans = [{"start": s, "end": s + 10, "label": "PERSON_NAME", "value": "Mary Jones"} for s in (0, 15)]
    record = {**_record("Alex Carter met Mary Jones.", spans=spans), "text": text}
    span_eval = evaluate_benchmark_file(_write(tmp_path, [record], scrubber="privasis_cleaner"))["span_eval"]
    assert _outcomes(span_eval, VALUE_TRACK)["PERSON_NAME"] == {MISSED: 2}
    assert track_recall(span_eval, PRIMARY_TRACK)[bench_eval.RECALL_RELAXED] == 0.0, "the span reading is per value"
    assert span_eval[bench_eval.TOKEN_OUTCOMES_KEY] == {
        f"PERSON_NAME|{MISSED}|{bench_eval.TOKEN_MASKED}": 2,
        f"PERSON_NAME|{MISSED}|{bench_eval.TOKEN_UNMASKED}": 2,
    }
    counts = bench_eval.token_counts(span_eval)
    assert (counts["pii_tokens"], counts[bench_eval.TOKEN_STRICT], counts[bench_eval.TOKEN_RELAXED]) == (4, 2, 2)
    assert (counts["tp"], counts["fp"]) == (2, 0)
    assert bench_eval.token_prf(span_eval)["recall"] == pytest.approx(1 / 2)
    assert span_eval[bench_eval.CHAR_FULL_KEY] == {"PERSON_NAME": 9}
    assert span_eval[bench_eval.CHAR_REMOVED_KEY] == {"PERSON_NAME": 9}
    assert span_eval[bench_eval.WORD_CHARS_KEY] == {f"{WORD_LABEL}|PERSON_NAME": 9}
    assert bench_eval.char_recall(span_eval) == bench_eval.char_recall(span_eval, mode=bench_eval.RELAXED) == pytest.approx(9 / 18)


def test_a_rewriter_token_level_reads_the_edit_not_the_verdict(tmp_path):
    # Two of three values gone (name: 2 tokens, e-mail: 3 with `com` kept), the address kept: the spans are full,
    # the token level counts the four words the rewrite changed.
    rewritten = TEXT.replace("Mary Jones", "Alex Carter").replace("mary@example.com", "alex.carter@icloud.com")
    span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(rewritten)], scrubber="privasis_cleaner"))["span_eval"]
    outcomes = _outcomes(span_eval, PRIMARY_TRACK)
    assert outcomes["PERSON_NAME"] == {FULL: 1} and outcomes["EMAIL"] == {FULL: 1} and outcomes["ADDRESS"] == {MISSED: 1}
    counts = bench_eval.token_counts(span_eval)
    assert (counts["pii_tokens"], counts[bench_eval.TOKEN_STRICT], counts[bench_eval.TOKEN_RELAXED]) == (14, 4, 4)
    by_label = bench_eval.token_recall_by_label(span_eval)
    assert by_label["EMAIL"][f"{bench_eval.TOKEN_STRICT}_recall"] == pytest.approx(2 / 3), "`com` was kept"
    assert by_label["ADDRESS"][f"{bench_eval.TOKEN_RELAXED}_recall"] == 0.0
    assert bench_eval.char_recall(span_eval) == pytest.approx(20 / 60)
    assert bench_eval.char_recall(span_eval, mode=bench_eval.RELAXED) == pytest.approx(20 / 60)


def test_a_masker_record_whose_masks_do_not_align_still_counts_its_tokens(tmp_path):
    # The mask is there but a stray edit (`accessed` -> `opened`) breaks the alignment: the record is scored on the
    # value track like a rewrite and diffed for its coverage. The name is gone, so its two tokens and nine characters
    # are recall hits; the changed words are no detections to judge, so the record adds nothing to the precision
    # side, which is NaN on this one-record file.
    scrubbed = TEXT.replace("Mary Jones", "[MASKED_PERSON]").replace("accessed", "opened")
    result = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)]))
    span_eval = result["span_eval"]
    assert span_eval["track_records"] == {VALUE_TRACK: 1} and span_eval[bench_eval.TOKENS_KEY] == 26
    assert span_eval[bench_eval.TOKEN_CONFUSION_KEY] == {} and span_eval[bench_eval.WORD_CHARS_KEY] == {}
    assert span_eval["word_confusion"] == {}, "the diff of an unaligned masker record judges nothing"
    assert span_eval[bench_eval.TOKEN_OUTCOMES_KEY][f"PERSON_NAME|{FULL}|{bench_eval.TOKEN_MASKED}"] == 2
    counts = bench_eval.token_counts(span_eval)
    assert (counts["pii_tokens"], counts[bench_eval.TOKEN_STRICT], counts["tp"], counts["fp"]) == (14, 2, 0, 0)
    assert span_eval[bench_eval.CHAR_FULL_KEY]["PERSON_NAME"] == span_eval[bench_eval.CHAR_REMOVED_KEY]["PERSON_NAME"] == 9
    row = file_frame([result]).iloc[0]
    assert row["token_recall"] == pytest.approx(2 / 14) and math.isnan(row["token_precision"])
    assert row["char_recall"] == pytest.approx(9 / 60) and math.isnan(row["char_precision"])
    assert row["token_source"] == row["char_source"] == bench_eval.TOKENS_FROM_MASKS


def test_char_label_frame_carries_both_readings(tmp_path):
    result = evaluate_benchmark_file(_write(tmp_path, [_record(MASKED)]))
    frame = bench_eval.char_label_frame([result]).set_index("label")
    assert list(frame.columns[-5:]) == [
        "n",
        bench_eval.CHAR_STRICT,
        bench_eval.CHAR_RELAXED,
        f"{bench_eval.CHAR_STRICT}_recall",
        f"{bench_eval.CHAR_RELAXED}_recall",
    ]
    address = frame.loc["ADDRESS"]
    assert (address["n"], address[bench_eval.CHAR_STRICT], address[bench_eval.CHAR_RELAXED]) == (11, 9, 9)
    assert address[f"{bench_eval.CHAR_STRICT}_recall"] == pytest.approx(9 / 11)
    assert address[f"{bench_eval.CHAR_RELAXED}_recall"] == pytest.approx(9 / 11)
    assert frame.loc["EMAIL", f"{bench_eval.CHAR_STRICT}_recall"] == 1.0
    assert bench_eval.char_label_frame([]).empty and "n" in bench_eval.char_label_frame([]).columns


# --- Identifying units: one rule for masks and surrogates (EVAL_VERSION 17) ---------------------------------------

# Two addresses with different local parts: a unit surviving in another e-mail-shaped string of the output counts
# as surviving (one outcome per identifier, all its mentions), so the fixture must not repeat `bartek`.
MAIL_TEXT = "Write to bartek@gmail.com or to b.marek@cispa.de today."
MAIL_SPANS = [
    {"start": 9, "end": 25, "label": "EMAIL", "value": "bartek@gmail.com"},
    {"start": 32, "end": 48, "label": "EMAIL", "value": "b.marek@cispa.de"},
]


def _mail_record(scrubbed, value="bartek@gmail.com"):
    span = next(span for span in MAIL_SPANS if span["value"] == value)
    return {**_record(scrubbed, spans=[span]), "text": MAIL_TEXT}


@pytest.mark.parametrize(
    ("masked", "rewritten", "outcome", "mask_edit", "rewrite_edit"),
    [
        # The public domain is no unit: removing the local part removes the identifier, however it is done.
        ("[MASKED_EMAIL_ADDRESS]@gmail.com", "gowniak@gmail.com", FULL, (1, 6), (1, 6)),
        # The whole mask covers three tokens; the surrogate keeps `com`, so its edit is two tokens of three.
        ("[MASKED_EMAIL_ADDRESS]", "b.kowalski@outlook.com", FULL, (3, 14), (2, 11)),
        # The local part survives: nothing identifying went away, whatever else moved.
        ("bartek@[MASKED_EMAIL_ADDRESS]", "bartek@icloud.com", MISSED, (2, 8), (1, 5)),
    ],
)
def test_a_mask_and_a_surrogate_over_the_same_units_read_alike(tmp_path, masked, rewritten, outcome, mask_edit, rewrite_edit):
    # The span verdict is the same for the mask and the surrogate; the token and character levels read the edit each
    # made, which may differ (`com` kept by a surrogate, covered by a mask).
    for scrubbed, scrubber, (hits, chars) in (
        (MAIL_TEXT.replace("bartek@gmail.com", masked), "toy", mask_edit),
        (MAIL_TEXT.replace("bartek@gmail.com", rewritten), "privasis_cleaner", rewrite_edit),
    ):
        span_eval = evaluate_benchmark_file(_write(tmp_path, [_mail_record(scrubbed)], scrubber=scrubber))["span_eval"]
        assert _outcomes(span_eval, PRIMARY_TRACK) == {"EMAIL": {outcome: 1}}, scrubbed
        counts = bench_eval.token_counts(span_eval)
        assert (counts["pii_tokens"], counts[bench_eval.TOKEN_STRICT]) == (3, hits), scrubbed
        assert span_eval[bench_eval.CHAR_GOLD_KEY] == {"EMAIL": 14} and span_eval[bench_eval.CHAR_REMOVED_KEY] == {"EMAIL": chars}


def test_an_organisation_domain_is_a_unit_of_its_own(tmp_path):
    # `b.marek@cispa.de` has the units `marek` and `cispa` (`b` is too short): a surrogate that keeps the employer's
    # domain leaves the span partial, and so does a mask over the local part alone.
    span_eval = evaluate_benchmark_file(
        _write(tmp_path, [_mail_record(MAIL_TEXT.replace("b.marek@cispa.de", "gowniak@cispa.de"), "b.marek@cispa.de")],
               scrubber="privasis_cleaner")
    )["span_eval"]
    assert _outcomes(span_eval, PRIMARY_TRACK) == {"EMAIL": {PARTIAL: 1}}
    (example,) = span_eval["examples"][f"{VALUE_TRACK}|EMAIL|{PARTIAL}"]
    assert example["units"] == ["cispa"], "the examples name the surviving units"
    masked = evaluate_benchmark_file(
        _write(tmp_path, [_mail_record(MAIL_TEXT.replace("b.marek@cispa", "[MASKED_EMAIL_ADDRESS]@cispa"), "b.marek@cispa.de")])
    )["span_eval"]
    assert _outcomes(masked, ALIGNED_TRACK) == {"EMAIL": {PARTIAL: 1}}
    assert masked["examples"][f"{ALIGNED_TRACK}|EMAIL|{PARTIAL}"][0]["units"] == ["cispa"]


def test_an_email_unit_survives_only_inside_an_email_shaped_string(tmp_path):
    # `Mary` in the salutation is the name span's leak, not the address's; the obfuscated spellings still are.
    for scrubbed, outcome in (
        (TEXT.replace("mary@example.com", "anna@icloud.com"), FULL),
        (TEXT.replace("mary@example.com", "mary [at] icloud.com"), MISSED),
        (TEXT.replace("mary@example.com", "mary at icloud dot com"), MISSED),
    ):
        span_eval = evaluate_benchmark_file(_write(tmp_path, [_record(scrubbed)], scrubber="privasis_cleaner"))["span_eval"]
        assert _outcomes(span_eval, VALUE_TRACK)["EMAIL"] == {outcome: 1}, scrubbed


@pytest.mark.parametrize(
    ("scrubbed", "outcome"),
    [
        ("Call 5551234567 today.", MISSED),
        ("Call (555) 123 4567 today.", MISSED),
        ("Call 555_123_4567 today.", MISSED),
        ("Call 555-123-9999 today.", PARTIAL),  # `555123` survives: six consecutive digits of the body
        ("Call 555-987-6543 today.", FULL),
        ("Call [MASKED_PHONE] today.", FULL),
    ],
)
def test_a_number_is_judged_on_its_digits_whatever_the_grouping(tmp_path, scrubbed, outcome):
    text = "Call 555-123-4567 today."
    spans = [{"start": 5, "end": 17, "label": "PHONE", "value": "555-123-4567"}]
    record = {**_record(scrubbed, spans=spans), "text": text}
    span_eval = evaluate_benchmark_file(_write(tmp_path, [record], scrubber="privasis_cleaner"))["span_eval"]
    assert _outcomes(span_eval, PRIMARY_TRACK) == {"PHONE": {outcome: 1}}


def test_a_partly_masked_number_keeps_its_units(tmp_path):
    text = "Call 555-123-4567 today."
    spans = [{"start": 5, "end": 17, "label": "PHONE", "value": "555-123-4567"}]
    for scrubbed, outcome in (
        ("Call 555-123-[MASKED_PHONE] today.", PARTIAL),  # `555123` uncovered
        ("Call 555-[MASKED_PHONE] today.", FULL),  # three digits left, under the six of a partial leak
        ("Call [MASKED_PHONE]-4567 today.", FULL),
    ):
        record = {**_record(scrubbed, spans=spans), "text": text}
        span_eval = evaluate_benchmark_file(_write(tmp_path, [record]))["span_eval"]
        assert _outcomes(span_eval, ALIGNED_TRACK) == {"PHONE": {outcome: 1}}, scrubbed


@pytest.mark.parametrize(
    ("value", "rewritten", "outcome"),
    [
        ("राहुल शर्मा", "राहुल वर्मा", PARTIAL),  # Devanagari has no case: the given name survives
        ("דוד כהן", "דוד לוי", PARTIAL),
        ("王小明", "王大華", FULL),  # one unspaced token: judged whole
        ("Mary Jones", "mary jones", MISSED),
        ("Dr. Mary Jones", "Dr. Anna Smith", FULL),  # the title is no unit
    ],
)
def test_name_units_cover_scripts_without_case(tmp_path, value, rewritten, outcome):
    text = f"Patient: {value}, seen today."
    spans = [{"start": 9, "end": 9 + len(value), "label": "PERSON_NAME", "value": value}]
    record = {**_record(text.replace(value, rewritten), spans=spans), "text": text}
    span_eval = evaluate_benchmark_file(_write(tmp_path, [record], scrubber="privasis_cleaner"))["span_eval"]
    assert _outcomes(span_eval, PRIMARY_TRACK) == {"PERSON_NAME": {outcome: 1}}


def test_a_word_diff_is_case_insensitive(tmp_path):
    span_eval = evaluate_benchmark_file(
        _write(tmp_path, [_record(TEXT.replace("Mary Jones", "MARY JONES").replace("accessed", "Accessed"))],
               scrubber="privasis_cleaner")
    )["span_eval"]
    assert span_eval["word_confusion"] == {} and span_eval[bench_eval.TOKEN_CONFUSION_KEY] == {}
    assert math.isnan(detection_prf(span_eval)["precision"])
