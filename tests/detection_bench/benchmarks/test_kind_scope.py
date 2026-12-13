"""Restricting a cached benchmark eval to a set of gold kinds."""

import json

import pytest

from src.detection_bench.benchmarks import eval as bench_eval
from src.detection_bench.benchmarks import kind_scope
from src.detection_bench.benchmarks.eval import (
    ALIGNED_TRACK,
    FULL,
    MISSED,
    PARTIAL,
    PRIMARY_TRACK,
    VALUE_TRACK,
    detection_prf,
    evaluate_benchmark_file,
    mask_type_accuracy,
)
from src.detection_bench.benchmarks.labels import COMMON_KINDS
from src.detection_bench.benchmarks.scope import claimed_kinds
from src.detection_bench.benchmarks.variety import GoldCounters
from src.detection_bench.random_split.leak_metrics import IGNORED_GT_TYPE, NO_GT_TYPE

TEXT = "Dear Mary Jones, your account mary@example.com was accessed from 12 Oak Street by a nurse, age 34."
VALUES = [
    ("PERSON_NAME", "Mary Jones"),
    ("EMAIL", "mary@example.com"),
    ("ADDRESS", "12 Oak Street"),
    ("OCCUPATION", "nurse"),
    ("AGE", "34"),
]
# Every kind removed except the nurse (out of scope, masked) and the age (out of scope, missed).
MASKED = (
    TEXT.replace("Mary Jones", "[MASKED_PERSON]")
    .replace("mary@example.com", "[MASKED_EMAIL_ADDRESS]")
    .replace("12 Oak Street", "[MASKED_LOCATION]")
    .replace("nurse", "[MASKED_PERSON]")
    .replace("accessed", "[MASKED_LOCATION]")
)
KINDS = frozenset({"PERSON_NAME", "EMAIL", "ADDRESS"})


def _record(scrubbed, **columns):
    spans = []
    for label, value in VALUES:
        start = TEXT.index(value)
        spans.append({"start": start, "end": start + len(value), "label": label, "value": value})
    return {
        "sample_id": "b:1",
        "user_id": "b:1",
        "text": TEXT,
        "spans": spans,
        "ignore_spans": [],
        "scrubbed_text": scrubbed,
        "meta": {"locale": "en_US"},
        **columns,
    }


def _result(tmp_path, records, *, scrubber="toy"):
    path = tmp_path / "nemotron_test" / f"documents.{scrubber}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return evaluate_benchmark_file(path)


def _labels(counter, index):
    return {key.split(bench_eval.KEY_SEP)[index] for key in counter}


@pytest.fixture
def masked_result(tmp_path):
    return _result(tmp_path, [_record(MASKED)])


def test_recall_side_counts_only_the_kept_kinds(masked_result):
    restricted = kind_scope.restrict_result(masked_result, KINDS)
    span_eval = restricted["span_eval"]
    assert span_eval["gold_spans"] == 3
    assert masked_result["span_eval"]["gold_spans"] == 5
    for track in (ALIGNED_TRACK, VALUE_TRACK, PRIMARY_TRACK):
        assert set(bench_eval.outcome_counts(span_eval, track)) == KINDS
    assert _labels(span_eval["group_outcomes"], 2) == KINDS
    assert set(span_eval[bench_eval.CHAR_GOLD_KEY]) == set(span_eval[bench_eval.CHAR_REMOVED_KEY]) == KINDS
    assert set(span_eval[bench_eval.CHAR_FULL_KEY]) == KINDS
    assert set(span_eval["exact_boundary"]) <= KINDS
    assert _labels(span_eval["gold_confusion"], 0) <= KINDS
    assert restricted[kind_scope.KINDS_KEY] == sorted(KINDS)
    # Records and masks are file-level counts and stay as they were.
    assert span_eval["records"] == masked_result["span_eval"]["records"]
    assert span_eval["n_masks"] == masked_result["span_eval"]["n_masks"] == 5


def test_masks_over_dropped_kinds_are_ignored_not_false_positives(masked_result):
    before = detection_prf(masked_result["span_eval"])
    after = detection_prf(kind_scope.restrict_result(masked_result, KINDS)["span_eval"])
    # The nurse mask was a hit; after the restriction it is neither a hit nor a miss.
    assert (before["tp"], before["fp"], before["ignored"]) == (4, 1, 0)
    assert (after["tp"], after["fp"], after["ignored"]) == (3, 1, 1)
    confusion = kind_scope.restrict_result(masked_result, KINDS)["span_eval"]["mask_confusion"]
    assert _labels(confusion, 1) <= KINDS | {NO_GT_TYPE, IGNORED_GT_TYPE}
    # Type accuracy leaves the ignored mask out, as it does for ignore spans.
    assert mask_type_accuracy(kind_scope.restrict_result(masked_result, KINDS)["span_eval"])["masks"] == 4


def test_recall_changes_only_through_the_dropped_kinds(masked_result):
    restricted = kind_scope.restrict_result(masked_result, KINDS)["span_eval"]
    full = bench_eval.outcome_counts(restricted, PRIMARY_TRACK)
    assert all(counts[FULL] == 1 and not counts[PARTIAL] and not counts[MISSED] for counts in full.values())
    assert bench_eval.track_recall(restricted, PRIMARY_TRACK)["recall_strict"] == 1.0
    assert bench_eval.track_recall(masked_result["span_eval"], PRIMARY_TRACK)["recall_strict"] == 0.8


def test_examples_and_the_original_are_untouched(masked_result):
    original = json.dumps(masked_result, sort_keys=True)
    restricted = kind_scope.restrict_result(masked_result, KINDS)
    assert json.dumps(masked_result, sort_keys=True) == original
    assert _labels(restricted["span_eval"]["examples"], 1) <= KINDS


def test_rewriter_ledger_and_radar_counters_follow_the_kinds(tmp_path):
    rewritten = (
        TEXT.replace("Mary Jones", "Anna Smith")
        .replace("mary@example.com", "anna@mail.org")
        .replace("12 Oak Street", "7 Elm Road")
        .replace("nurse", "clerk")
    )
    ledger = json.dumps(
        [
            {"original": "Mary Jones", "replacement": "Anna Smith", "type": "PERSON"},
            {"original": "mary@example.com", "replacement": "anna@mail.org", "type": "EMAIL_ADDRESS"},
            {"original": "12 Oak Street", "replacement": "7 Elm Road", "type": "LOCATION"},
            {"original": "nurse", "replacement": "clerk", "type": "OCCUPATION"},
        ]
    )
    result = _result(tmp_path, [_record(rewritten, openpipe_replacements=ledger)], scrubber="openpipe_radar")
    restricted = kind_scope.restrict_result(result, KINDS)["span_eval"]
    assert _labels(restricted["ledger_confusion"], 1) <= KINDS | {NO_GT_TYPE, IGNORED_GT_TYPE}
    before, after = detection_prf(result["span_eval"]), detection_prf(restricted)
    assert before["tp"] - after["tp"] == after["ignored"] - before["ignored"] == 1
    radar = restricted["radar"]
    assert radar["spans"] == 3
    for name in ("outcomes", "distances", "surrogates", "surrogate_docs", "examples"):
        assert _labels(radar[name], 0) <= KINDS, name
    assert _labels(restricted["anonymizer"]["replacement_outcomes"], 0) <= KINDS if restricted.get("anonymizer") else True


def test_none_means_no_restriction(masked_result):
    assert kind_scope.restrict_results([masked_result], None) == [masked_result]
    counters = GoldCounters(values={"EMAIL": {"a@b.c": 1}, "AGE": {"34": 1}}, docs={"EMAIL": {"a@b.c": 1}, "AGE": {"34": 1}})
    assert kind_scope.restrict_gold_counters(counters, None) is counters
    assert set(kind_scope.restrict_gold_counters(counters, KINDS).values) == {"EMAIL"}
    assert set(kind_scope.restrict_gold_counters(counters, KINDS).docs) == {"EMAIL"}


def test_scope_tag_names_the_common_set():
    assert kind_scope.scope_tag(None) == ""
    assert kind_scope.scope_tag(list(COMMON_KINDS)) == kind_scope.COMMON_TAG
    assert kind_scope.scope_tag(KINDS) == "3kinds"


def test_common_kinds_are_claimed_by_every_scrubber_but_the_narrow_one():
    """The stated basis of the set: every scrubber but Scrubadub claims all of it, save for the government-id
    kinds Piiranha / Presidio each lack one of."""
    wide = ("presidio", "piiranha", "openpipe", "openpipe_radar", "privasis_cleaner", "anonymizer_4b",
            "privacy_filter")
    for scrubber in wide:
        missing = frozenset(COMMON_KINDS) - claimed_kinds(scrubber)
        assert missing <= {"NATIONAL_ID", "PASSPORT"}, (scrubber, missing)
    # PII-RADAR's 21-field schema has no account number.
    assert frozenset(COMMON_KINDS) - claimed_kinds("radar") == {"ACCOUNT_NUMBER"}
    assert len(COMMON_KINDS) == len(set(COMMON_KINDS))


def test_claimed_scope_is_the_scrubber_promise_inside_the_shared_one():
    assert kind_scope.claimed_scope("presidio") == claimed_kinds("presidio")
    common = frozenset(COMMON_KINDS)
    for scrubber in ("presidio", "scrubadub", "privacy_filter", "radar_text", "anonymizer_4b"):
        scoped = kind_scope.claimed_scope(scrubber, common)
        assert scoped == claimed_kinds(scrubber) & common
    # Scrubadub is why the switch exists: most of the shared vocabulary is not its to find.
    assert len(kind_scope.claimed_scope("scrubadub", common)) == 4
    assert "PERSON_NAME" not in kind_scope.claimed_scope("scrubadub", common)


def test_unclaimed_kinds_leave_recall_without_becoming_false_positives(tmp_path):
    """Scrubadub claims neither names nor addresses: both leave its denominator, and its name mask is ignored."""
    result = _result(tmp_path, [_record(MASKED)], scrubber="scrubadub")
    (restricted,) = kind_scope.restrict_results_to_claimed([result], KINDS)
    span_eval = restricted["span_eval"]
    assert restricted[kind_scope.KINDS_KEY] == ["EMAIL"]
    assert span_eval["gold_spans"] == 1
    assert bench_eval.track_recall(span_eval, PRIMARY_TRACK)["recall_strict"] == 1.0
    before, after = detection_prf(result["span_eval"]), detection_prf(span_eval)
    assert (before["tp"], before["fp"]) == (4, 1)
    # Only the e-mail mask is still a hit; the name, address and occupation masks are ignored, not charged.
    assert (after["tp"], after["fp"], after["ignored"]) == (1, 1, 3)


def test_claimed_restriction_is_a_no_op_for_a_scrubber_that_claims_everything(tmp_path):
    result = _result(tmp_path, [_record(MASKED)], scrubber="openpipe")
    (claimed,) = kind_scope.restrict_results_to_claimed([result], KINDS)
    (shared,) = kind_scope.restrict_results([result], KINDS)
    assert claimed["span_eval"] == shared["span_eval"]


def test_claimed_scope_frame_reports_the_denominator(tmp_path):
    results = [
        _result(tmp_path, [_record(MASKED)], scrubber="scrubadub"),
        _result(tmp_path, [_record(MASKED)], scrubber="openpipe"),
    ]
    frame = kind_scope.claimed_scope_frame(results, KINDS).set_index("scrubber")
    # `KINDS` is three kinds of one gold span each; Scrubadub claims only the e-mail.
    assert frame.loc["scrubadub", "claimed_kinds"] == 1
    assert (frame.loc["scrubadub", "gold_spans"], frame.loc["scrubadub", "in_scope_spans"]) == (3, 1)
    assert frame.loc["scrubadub", "in_scope_share"] == pytest.approx(1 / 3)
    assert "PERSON_NAME 1" in frame.loc["scrubadub", "dropped_top"]
    assert frame.loc["openpipe", "in_scope_share"] == 1.0
    assert frame.loc["openpipe", "dropped_top"] == ""


def test_claimed_scope_tag_extends_the_shared_tag():
    assert kind_scope.claimed_scope_tag(None) == kind_scope.CLAIMED_TAG
    assert kind_scope.claimed_scope_tag(COMMON_KINDS) == f"{kind_scope.COMMON_TAG}.{kind_scope.CLAIMED_TAG}"


def test_untouched_spans_follow_the_kind_scope(masked_result):
    restricted = kind_scope.restrict_result(masked_result, KINDS)["span_eval"]
    # The missed age was the only untouched span, and AGE leaves the scope.
    assert bench_eval.untouched_counts(masked_result["span_eval"], PRIMARY_TRACK) == {"AGE": 1}
    assert bench_eval.untouched_counts(restricted, PRIMARY_TRACK) == {}
    assert bench_eval.track_recall(restricted, PRIMARY_TRACK)[bench_eval.RECALL_RELAXED] == 1.0
    assert bench_eval.track_recall(masked_result["span_eval"], PRIMARY_TRACK)[bench_eval.RECALL_RELAXED] == 0.8


def test_token_counters_follow_the_kind_scope(masked_result):
    before = bench_eval.token_counts(masked_result["span_eval"])
    restricted = kind_scope.restrict_result(masked_result, KINDS)["span_eval"]
    after = bench_eval.token_counts(restricted)
    # Ten masked tokens: nine PII (the nurse among them), `accessed` the one false positive. After the restriction
    # the nurse token is ignored rather than a hit, and the missed age leaves the PII tokens.
    assert (before["tp"], before["fp"], before["ignored"], before["pii_tokens"]) == (9, 1, 0, 10)
    assert (after["tp"], after["fp"], after["ignored"], after["pii_tokens"]) == (8, 1, 1, 8)
    assert _labels(restricted[bench_eval.TOKEN_OUTCOMES_KEY], 0) == KINDS
    assert _labels(restricted[bench_eval.TOKEN_CONFUSION_KEY], 1) <= KINDS | {NO_GT_TYPE, IGNORED_GT_TYPE}
    assert bench_eval.token_prf(restricted)["recall"] == 1.0
    assert bench_eval.token_prf(masked_result["span_eval"])["recall"] == pytest.approx(9 / 10)


def test_spill_and_char_counters_follow_the_kind_scope(tmp_path):
    # `a nurse` masked for the gold `nurse`: the mask spills onto the clean token `a`. OCCUPATION leaves the
    # scope, so the spill is ignored with its hit and the strict precision equals the relaxed one afterwards.
    spilled = (
        TEXT.replace("Mary Jones", "[MASKED_PERSON]")
        .replace("mary@example.com", "[MASKED_EMAIL_ADDRESS]")
        .replace("12 Oak Street", "[MASKED_LOCATION]")
        .replace("a nurse", "[MASKED_PERSON]")
        .replace("accessed", "[MASKED_LOCATION]")
    )
    result = _result(tmp_path, [_record(spilled)])
    before, after = result["span_eval"], kind_scope.restrict_result(result, KINDS)["span_eval"]
    assert before[bench_eval.MASK_SPILL_KEY] == {"PERSON|OCCUPATION": 1}
    strict, relaxed = detection_prf(before), detection_prf(before, mode=bench_eval.RELAXED)
    assert (strict["tp"], strict["fp"]) == (3, 2) and (relaxed["tp"], relaxed["fp"]) == (4, 1)
    assert after[bench_eval.MASK_SPILL_KEY] == {f"PERSON|{IGNORED_GT_TYPE}": 1}
    strict, relaxed = detection_prf(after), detection_prf(after, mode=bench_eval.RELAXED)
    assert (strict["tp"], strict["fp"], strict["ignored"], strict["spills"]) == (3, 1, 1, 0)
    assert strict["precision"] == relaxed["precision"] == pytest.approx(3 / 4)
    assert before[bench_eval.MASK_CHARS_KEY]["PERSON|OCCUPATION"] == 5
    assert after[bench_eval.MASK_CHARS_KEY][f"PERSON|{IGNORED_GT_TYPE}"] == 5
    # Token characters only: `accessed` (8) and the `a` of `a nurse` (1) are the false-positive characters.
    assert bench_eval.char_prf(before)["precision"] == pytest.approx(39 / 48)
    assert bench_eval.char_prf(after)["precision"] == pytest.approx(34 / 43)
    assert set(after[bench_eval.CHAR_GOLD_KEY]) == set(after[bench_eval.CHAR_REMOVED_KEY]) == KINDS
    assert set(after[bench_eval.CHAR_FULL_KEY]) == KINDS
    assert bench_eval.char_recall(after) == bench_eval.char_recall(after, mode=bench_eval.RELAXED) == 1.0


def _span_frame():
    """Four `replaced_spans` rows: OpenPipe claims no IP address, PII-RADAR claims both; OCCUPATION is outside the
    taxonomy for both."""
    import pandas as pd

    return pd.DataFrame(
        [
            {"scrubber": "openpipe_radar", "label": "EMAIL", "surrogate": "a@b.com"},
            {"scrubber": "openpipe_radar", "label": "IPV4", "surrogate": "8.8.8.8"},
            {"scrubber": "radar_lora_2x", "label": "IPV4", "surrogate": "1.1.1.1"},
            {"scrubber": "radar_lora_2x", "label": "OCCUPATION", "surrogate": "nurse"},
        ]
    )


def test_restrict_spans_drops_the_kinds_a_row_s_own_scrubber_does_not_claim():
    from src.detection_bench.benchmarks.labels import PII_KINDS

    spans = _span_frame()
    scoped = kind_scope.restrict_spans(spans, PII_KINDS)
    assert list(zip(scoped["scrubber"], scoped["label"])) == [
        ("openpipe_radar", "EMAIL"),
        ("radar_lora_2x", "IPV4"),
    ]
    assert "IPV4" not in claimed_kinds("openpipe_radar")
    # The shared scope alone keeps OpenPipe's IP span and still drops the kind outside the taxonomy.
    shared = kind_scope.restrict_spans(spans, PII_KINDS, per_scrubber=False)
    assert sorted(shared["label"]) == ["EMAIL", "IPV4", "IPV4"]
    assert len(kind_scope.restrict_spans(spans, None, per_scrubber=False)) == len(spans)
