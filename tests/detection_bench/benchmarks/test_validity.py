"""Validity of the regenerated values: the shape grade and the frames built on it."""

from collections import Counter

import pytest

from src.detection_bench.benchmarks.radar import PLACEHOLDER, REGENERATED
from src.detection_bench.benchmarks.shapes import NO_KIND, SHAPE_RE_BY_KIND
from src.detection_bench.benchmarks.validity import (
    GOLD,
    GRADABLE_LABELS,
    GRADES,
    INVALID,
    TEXT,
    VALID,
    Grade,
    gold_counters_by_key,
    gold_validity_frame,
    grade_value,
    grade_values,
    is_gradable,
    looks_like_frame,
    pooled_validity_frame,
    surrogate_counters_by_key,
    validity_frame,
    validity_stats,
    values_to_grade,
)


@pytest.mark.parametrize(
    ("value", "label", "grade", "looks_like"),
    [
        ("anna.carter@gmail.com", "EMAIL", VALID, None),
        ("anna (at) gmail (dot) com", "EMAIL", VALID, None),
        ("Molly Valencia", "EMAIL", INVALID, TEXT),
        ("1984-03-12", "EMAIL", INVALID, "DATE"),
        ("4539 1488 0343 6467", "CREDIT_CARD", VALID, None),
        # A checksum failure is still a card shape: the grade is regex only.
        ("4111 1111 1111 1112", "CREDIT_CARD", VALID, None),
        ("Card 1234 5678 9012 3456", "CREDIT_CARD", INVALID, "GENERIC_ID"),
        ("+44 20 7946 0958", "PHONE", VALID, None),
        ("PhoneNumber", "PHONE", INVALID, TEXT),
        ("You can reach me via email or phone.", "PHONE", INVALID, TEXT),
        ("1984-03-12", "DOB", VALID, None),
        # An ISO timestamp is not a date shape and fits no other kind either.
        ("2025-10-25T12:57:11", "DATE", INVALID, NO_KIND),
        ("93.184.216.34", "IPV4", VALID, None),
        ("AET-3452-9182", "GENERIC_ID", VALID, None),
    ],
)
def test_grade_value_is_the_shape_regex(value, label, grade, looks_like):
    assert grade_value(value, label) == Grade(grade, looks_like)


def test_gradable_labels_are_structured_kinds_with_a_shape():
    assert GRADABLE_LABELS <= set(SHAPE_RE_BY_KIND)
    assert is_gradable("PHONE") and is_gradable("DOB") and is_gradable("SSN")
    assert not is_gradable("PERSON_NAME") and not is_gradable("TIME") and not is_gradable("OTHER_EVENT")


def test_grade_values_grades_distinct_values_of_gradable_labels_only():
    grades = grade_values({"EMAIL": ["a@gmail.com", "not an email", "a@gmail.com"], "PERSON_NAME": {"Anna Carter"}})
    assert grades == {"EMAIL": {"a@gmail.com": Grade(VALID), "not an email": Grade(INVALID, TEXT)}}


GRADES_BY_LABEL = {
    "EMAIL": {
        "a@gmail.com": Grade(VALID),
        "b@example.com": Grade(VALID),
        "Molly Valencia": Grade(INVALID, TEXT),
        "1984-03-12": Grade(INVALID, "DATE"),
    },
}
EMAILS = Counter({"a@gmail.com": 4, "b@example.com": 2, "Molly Valencia": 3, "1984-03-12": 1})


def test_validity_stats_is_valid_over_spans():
    assert validity_stats(EMAILS, GRADES_BY_LABEL["EMAIL"]) == {"n": 10, VALID: 6, INVALID: 4, "valid_rate": 0.6}
    assert GRADES == (VALID, INVALID)


def _result(benchmark, scrubber, surrogates):
    return {
        "benchmark": benchmark,
        "dataset": benchmark,
        "data_type": "test",
        "scrubber": scrubber,
        "file": f"documents.{scrubber}.jsonl",
        "span_eval": {"radar": {"surrogates": surrogates}},
    }


RESULTS = [
    _result(
        "spy_legal",
        "anonymizer_4b",
        {
            f"EMAIL|{REGENERATED}|a@gmail.com": 4,
            f"EMAIL|{REGENERATED}|Molly Valencia": 3,
            f"EMAIL|{PLACEHOLDER}|[EMAIL]": 5,
            f"PERSON_NAME|{REGENERATED}|Alex Carter": 2,
        },
    ),
    _result("spy_medical", "anonymizer_4b", {f"EMAIL|{REGENERATED}|1984-03-12": 1}),
]
GOLD_BY_BENCHMARK = {
    "spy_legal": {"EMAIL": Counter({"a@gmail.com": 1, "b@example.com": 1}), "PERSON_NAME": Counter({"Sam Lee": 1})},
    "spy_medical": {"EMAIL": Counter({"a@gmail.com": 2})},
}


def test_counters_keep_regenerated_gradable_spans_only():
    surrogates = surrogate_counters_by_key(RESULTS)
    assert surrogates == {("anonymizer_4b", "EMAIL"): Counter({"a@gmail.com": 4, "Molly Valencia": 3, "1984-03-12": 1})}
    gold = gold_counters_by_key(GOLD_BY_BENCHMARK)
    assert gold == {(GOLD, "EMAIL"): Counter({"a@gmail.com": 3, "b@example.com": 1})}
    assert values_to_grade(surrogates, gold) == {"EMAIL": {"a@gmail.com", "Molly Valencia", "1984-03-12", "b@example.com"}}


def test_frames_per_file_pooled_and_gold():
    per_file = validity_frame(RESULTS, GRADES_BY_LABEL).set_index(["benchmark", "label"])
    assert per_file.loc[("spy_legal", "EMAIL"), "n"] == 7
    assert per_file.loc[("spy_legal", "EMAIL"), "valid_rate"] == pytest.approx(4 / 7)
    assert per_file.loc[("spy_medical", "EMAIL"), "valid_rate"] == 0.0
    pooled = pooled_validity_frame(surrogate_counters_by_key(RESULTS), GRADES_BY_LABEL).set_index(["scrubber", "label"])
    assert pooled.loc[("anonymizer_4b", "EMAIL"), "n"] == 8
    assert pooled.loc[("anonymizer_4b", "EMAIL"), "valid_rate"] == 0.5
    gold = gold_validity_frame(GOLD_BY_BENCHMARK, GRADES_BY_LABEL).set_index(["benchmark", "label"])
    assert gold.loc[("spy_legal", "EMAIL"), "valid_rate"] == 1.0 and gold.loc[("spy_medical", "EMAIL"), "n"] == 2
    reference = pooled_validity_frame(gold_counters_by_key(GOLD_BY_BENCHMARK), GRADES_BY_LABEL)
    assert list(reference.scrubber) == [GOLD] and reference.iloc[0]["valid_rate"] == 1.0


def test_looks_like_frame_ranks_what_invalid_surrogates_are_shaped_like():
    frame = looks_like_frame({("anonymizer_4b", "EMAIL"): EMAILS}, GRADES_BY_LABEL, top=2).set_index("rank")
    assert list(frame.looks_like) == [TEXT, "DATE"]
    assert frame.loc[1, "spans"] == 3 and frame.loc[1, "share"] == pytest.approx(0.3)
    assert frame.loc[2, "spans"] == 1 and frame.loc[2, "share"] == pytest.approx(0.1)
