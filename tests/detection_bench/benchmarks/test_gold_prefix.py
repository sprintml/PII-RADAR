"""``Label: value`` gold spans lose their field label before scoring, on the benchmarks whose spec asks for it."""

import json

import pytest

from src.detection_bench.benchmarks import eval as bench_eval
from src.detection_bench.benchmarks.eval import PRIMARY_TRACK
from src.detection_bench.benchmarks.gold_prefix import (
    label_prefix_length,
    strip_record_prefixes,
    strip_span_prefix,
    strips_label_prefix,
)


@pytest.mark.parametrize(
    ("value", "stripped"),
    [
        ("Date of Birth: 1959-06-20", "1959-06-20"),
        ("Age: 64", "64"),
        ("S/o: Madhusudan Patel", "Madhusudan Patel"),
        ("Geburtsdatum:\t30. Dezember 2000", "30. Dezember 2000"),
        ("姓名： 王小明", "王小明"),
        ("12:30 PM", "12:30 PM"),  # digits before the colon: a clock time, not a label
        ("https://example.org/x", "https://example.org/x"),  # no blank after the colon
        ("Name:John", "Name:John"),
        ("Aadhaar Card No. 4382 7610 2958", "Aadhaar Card No. 4382 7610 2958"),  # no colon: out of reach
        ("Note: ", "Note: "),  # nothing left after the prefix
    ],
)
def test_label_prefix_length_cuts_only_a_colon_closed_label(value, stripped):
    assert value[label_prefix_length(value) :] == stripped


def test_strip_span_prefix_moves_the_start_and_keeps_the_end():
    span = {"start": 10, "end": 35, "label": "DOB", "value": "Date of Birth: 1959-06-20", "section": "profile"}
    assert strip_span_prefix(span) == {"start": 25, "end": 35, "label": "DOB", "value": "1959-06-20", "section": "profile"}
    plain = {"start": 0, "end": 4, "label": "PERSON_NAME", "value": "Mary"}
    assert strip_span_prefix(plain) is plain


def test_only_the_privasis_benchmarks_strip():
    assert strips_label_prefix("privasis_zero_hard") and strips_label_prefix("privasis_zero_vanilla")
    assert not strips_label_prefix("nemotron_test") and not strips_label_prefix("no_such_benchmark")
    record = {"spans": [{"start": 0, "end": 7, "label": "AGE", "value": "Age: 64"}]}
    assert strip_record_prefixes(record, "nemotron_test") is record
    assert strip_record_prefixes(record, "privasis_zero_hard")["spans"] == [
        {"start": 5, "end": 7, "label": "AGE", "value": "64"}
    ]
    assert strip_record_prefixes({"spans": []}, "privasis_zero_hard") == {"spans": []}


def _file(tmp_path, benchmark, scrubbed):
    text = "Sex: Male, Age: 64\nDate of Birth: 1959-06-20\n"
    spans = [
        {"start": 11, "end": 18, "label": "DOB", "value": "Age: 64"},
        {"start": 19, "end": 44, "label": "DOB", "value": "Date of Birth: 1959-06-20"},
    ]
    assert [text[s["start"] : s["end"]] for s in spans] == [s["value"] for s in spans]
    record = {"sample_id": "p:1", "user_id": "p:1", "text": text, "spans": spans, "ignore_spans": [], "scrubbed_text": scrubbed}
    path = tmp_path / benchmark / "documents.toy.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def test_a_masked_value_under_its_label_is_a_full_hit_on_privasis(tmp_path):
    masked = "Sex: Male, Age: [MASKED_AGE]\nDate of Birth: [MASKED_DATE]\n"
    span_eval = bench_eval.evaluate_benchmark_file(_file(tmp_path, "privasis_zero_hard", masked))["span_eval"]
    assert bench_eval.outcome_counts(span_eval, PRIMARY_TRACK)["DOB"] == {"full": 2}


def test_a_surviving_value_under_an_edited_label_is_a_miss_on_privasis(tmp_path):
    # The label is rewritten but the value stays: with the prefix still in the span this used to pass as removed.
    rewritten = "Sex: Male, Years: 64\nBorn: 1959-06-20\n"
    span_eval = bench_eval.evaluate_benchmark_file(_file(tmp_path, "privasis_zero_hard", rewritten))["span_eval"]
    assert bench_eval.outcome_counts(span_eval, PRIMARY_TRACK)["DOB"] == {"missed": 2}


def test_other_benchmarks_reach_the_value_through_the_anchor_instead(tmp_path):
    # No prefix strip on Nemotron, but `gold_anchor` extracts the number and the date out of the labelled spans.
    masked = "Sex: Male, Age: [MASKED_AGE]\nDate of Birth: [MASKED_DATE]\n"
    span_eval = bench_eval.evaluate_benchmark_file(_file(tmp_path, "nemotron_test", masked))["span_eval"]
    assert bench_eval.outcome_counts(span_eval, PRIMARY_TRACK)["DOB"] == {"full": 2}
    assert span_eval["gold_anchor"] == {"DOB|moved": 2}
