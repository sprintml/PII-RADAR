"""`evaluate_scrubbed_file` on records that carry their own gold spans (the benchmark path)."""

import json
import math

import pytest

from src.detection_bench.common.labels import GT_TYPE_BY_MASK_LABEL, UNMAPPED_MASK_LABELS
from src.detection_bench.openpii_corpus.profile_values import mask_spans_in_filled
from src.detection_bench.random_split.leak_metrics import (
    ScrubbedFileAccumulator,
    evaluate_scrubbed_file,
    extract_clean_chunks,
    mask_coverage,
    mask_verdicts,
    type_accuracy,
    type_classification_counts,
)

TEXT = (
    "Dear Mary Jones, your account mary@example.com was accessed on 2024-01-02. "
    + "This paragraph carries no personal information at all and is long enough to be a clean chunk. " * 2
)


def _record(scrubbed, *, ignore_spans=(), sample_id="b:1"):
    return {
        "sample_id": sample_id,
        "user_id": sample_id,
        "text": TEXT,
        "spans": [
            {"start": 5, "end": 15, "label": "PERSON_NAME", "value": "Mary Jones"},
            {"start": 30, "end": 46, "label": "EMAIL", "value": "mary@example.com"},
            {"start": 63, "end": 73, "label": "DATE", "value": "2024-01-02"},
        ],
        "ignore_spans": list(ignore_spans),
        "scrubbed_text": scrubbed,
    }


def _write(tmp_path, records):
    path = tmp_path / "some_benchmark" / "documents.toy.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_aligned_masks_give_offset_based_leaks_and_mask_precision(tmp_path):
    scrubbed = TEXT.replace("Mary Jones", "[MASKED_PERSON]").replace("mary@example.com", "[MASKED_EMAIL]")
    scrubbed = scrubbed.replace("no personal", "[MASKED_LOCATION] personal", 1)  # one false positive
    result = evaluate_scrubbed_file(_write(tmp_path, [_record(scrubbed)]))
    assert result["records_aligned"] == 1 and result["records_value_fallback"] == 0
    assert result["per_type"]["PERSON_NAME"] == {"n": 1, "value_leak": 0}
    assert result["per_type"]["EMAIL"] == {"n": 1, "value_leak": 0}
    assert result["per_type"]["DATE"] == {"n": 1, "value_leak": 1, "full_leak": 1}
    assert result["mask_verdicts"] == {"PERSON": {"tp": 1}, "EMAIL": {"tp": 1}, "LOCATION": {"fp": 1}}
    assert result["mask_confusion"] == {"PERSON|PERSON_NAME": 1, "EMAIL|EMAIL": 1, "LOCATION|NONE": 1}
    assert result["fully_clean_records"] == 0


def test_partial_coverage_is_a_partial_leak_not_a_full_one(tmp_path):
    scrubbed = TEXT.replace("Mary", "[MASKED_PERSON]")  # "Jones" survives
    result = evaluate_scrubbed_file(_write(tmp_path, [_record(scrubbed)]))
    stats = result["per_type"]["PERSON_NAME"]
    assert stats.get("full_leak", 0) == 0 and stats["partial_leak"] == 1
    assert stats["value_leak"] == 0, "the whole value is gone, only a token survives"


def test_rewritten_prose_falls_back_to_value_search(tmp_path):
    scrubbed = "Dear customer, your account was accessed on 2024-01-02. Nothing else to see."
    result = evaluate_scrubbed_file(_write(tmp_path, [_record(scrubbed)]))
    assert result["records_value_fallback"] == 1 and result["fp_unmeasurable_records"] == 1
    assert result["per_type"]["DATE"]["full_leak"] == 1
    assert result["per_type"]["EMAIL"].get("full_leak", 0) == 0
    assert result["mask_verdicts"] == {}


def test_masks_over_ignore_spans_are_neither_hits_nor_false_positives():
    text = "Ask Bob Ray or Ann Lee."
    scrubbed = "Ask [MASKED_PERSON] or [MASKED_PERSON]."
    verdicts, confusion = mask_verdicts(
        scrubbed, text, [("PERSON_NAME", "Bob Ray")], ignore_values=[("PERSON_NAME", "Ann Lee")]
    )
    assert verdicts == {("PERSON", "tp"): 1, ("PERSON", "ignored"): 1}
    assert confusion == {("PERSON", "PERSON_NAME"): 1, ("PERSON", "IGNORED"): 1}


def test_mask_coverage_fraction():
    masks = [("X", 0, 5), ("Y", 8, 10)]
    assert mask_coverage(masks, 0, 5) == 1.0
    assert mask_coverage(masks, 3, 9) == 0.5
    assert mask_coverage(masks, 5, 8) == 0.0


def test_type_classification_judges_only_true_positive_masks():
    confusion = {
        "PERSON|NAME": 3,
        "DATE_TIME|NAME": 1,  # mapped label, wrong GT type
        "US_BANK_NUMBER|CREDIT_CARD": 2,  # unmapped label: masked but misclassified
        "CREDIT_CARD|CREDIT_CARD": 2,
        "LOCATION|NONE": 5,  # false positive, excluded
        "PERSON|IGNORED": 4,  # ignore-span hit, excluded
    }
    counts = type_classification_counts(confusion)
    assert counts["NAME"] == {"total": 4, "correct": 3}
    assert counts["CREDIT_CARD"] == {"total": 4, "correct": 2}
    assert type_accuracy(counts) == 5 / 8


def test_type_accuracy_is_nan_without_true_positives():
    assert math.isnan(type_accuracy({}))
    assert math.isnan(type_accuracy(type_classification_counts({"URL|NONE": 7})))


@pytest.mark.parametrize(
    ("module_name", "attr", "labels_are_values"),
    [
        ("presidio_detector", "DEFAULT_PRESIDIO_ENTITIES", False),
        ("scrubadub_detector", "DEFAULT_SCRUBADUB_LABEL_MAPPING", True),
        ("piiranha_detector", "DEFAULT_PIIRANHA_LABEL_MAPPING", True),
        ("openpipe_detector", "DEFAULT_OPENPIPE_LABEL_MAPPING", True),
        ("privacy_filter_detector", "DEFAULT_PRIVACY_FILTER_LABEL_MAPPING", True),
        ("prompted_llm", "MASK_LABEL_BY_TYPE", True),
        ("prompted_llm", "SHINRAI_LABEL_BY_TYPE", True),
    ],
)
def test_every_detector_label_is_mapped_or_explicitly_unmapped(module_name, attr, labels_are_values):
    module = pytest.importorskip(f"src.detection_bench.pii_detect.{module_name}")
    vocabulary = getattr(module, attr)
    labels = set(vocabulary.values()) if labels_are_values else set(vocabulary)
    unaccounted = labels - GT_TYPE_BY_MASK_LABEL.keys() - UNMAPPED_MASK_LABELS
    assert not unaccounted, f"labels missing from GT_TYPE_BY_MASK_LABEL / UNMAPPED_MASK_LABELS: {sorted(unaccounted)}"


def test_mapped_and_unmapped_label_sets_are_disjoint():
    overlap = GT_TYPE_BY_MASK_LABEL.keys() & UNMAPPED_MASK_LABELS
    assert not overlap, f"labels declared both mapped and unmapped: {sorted(overlap)}"


def test_clean_chunks_come_from_the_gaps_between_gold_spans():
    chunks = extract_clean_chunks(_record(TEXT))
    assert len(chunks) == 1, "only the long trailing paragraph is a clean chunk; the short gaps are not"
    assert chunks[0] in TEXT and "mary@example.com" not in chunks[0]
    assert extract_clean_chunks({"text": TEXT, "scrubbed_text": TEXT}) == []


def test_max_examples_caps_the_stored_leak_examples(tmp_path):
    scrubbed = TEXT  # nothing masked: every type leaks in every record
    path = _write(tmp_path, [_record(scrubbed, sample_id="b:1"), _record(scrubbed, sample_id="b:2")])
    unbounded = evaluate_scrubbed_file(path)
    capped = evaluate_scrubbed_file(path, max_examples=1)
    assert {k: len(v) for k, v in unbounded["examples"].items()} == {"PERSON_NAME": 2, "EMAIL": 2, "DATE": 2}
    assert {k: len(v) for k, v in capped["examples"].items()} == {"PERSON_NAME": 1, "EMAIL": 1, "DATE": 1}
    assert {k: v for k, v in capped.items() if k != "examples"} == {k: v for k, v in unbounded.items() if k != "examples"}


def test_accumulator_hands_back_the_alignment_it_used(tmp_path):
    scrubbed = TEXT.replace("Mary Jones", "[MASKED_PERSON]")
    accumulator = ScrubbedFileAccumulator(_write(tmp_path, [_record(scrubbed)]))
    view = accumulator.add(_record(scrubbed))
    assert view is not None
    assert view.aligned_masks == mask_spans_in_filled(scrubbed, TEXT) == [("PERSON", 5, 15)]
    assert [label for label, *_ in view.gold_spans] == ["PERSON_NAME", "EMAIL", "DATE"]
    assert accumulator.add({"text": TEXT, "scrubbed_text": TEXT}) is None, "no spans, no profile: only mask stats"
    assert accumulator.records == 2 and accumulator.records_with_gt == 1
