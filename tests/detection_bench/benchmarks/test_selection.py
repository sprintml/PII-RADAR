import json
import math

import pytest

from src.detection_bench.benchmarks import selection as s
from src.detection_bench.benchmarks.selection_tokens import source_tokens, tokenizer_info


def record(text="Contact Mary Jones tomorrow.", output="Contact Mark Smith tomorrow.", **extra):
    return {"sample_id": "one", "text": text, "scrubbed_text": output, "language": "en",
            "spans": [{"start": 8, "end": 18, "label": "PERSON_NAME", "value": "Mary Jones"}],
            "ignore_spans": [], **extra}


def entry(original="Mary Jones", replacement="Mark Smith"):
    return {"original": original, "replacement": replacement}


@pytest.mark.parametrize("prediction,expected", [([(8, 18)], (10, 0, 0)),
    ([(8, 12)], (4, 0, 6)), ([(0, 18)], (10, 8, 0)), ([], (0, 0, 10))])
def test_character_counts(prediction, expected):
    counts = s.score_intervals(record()["text"], [(8, 18)], prediction)
    assert tuple(counts[f"char_{key}"] for key in ("tp", "fp", "fn")) == expected


def test_masks_and_surrogates_have_identical_selection_scores():
    original = record()
    masked = record(output="Contact [MASKED_PERSON] tomorrow.")
    surrogate = record(anonymizer_replacements=[entry()])
    a, b = s.reconstruct(masked, "pplx"), s.reconstruct(surrogate, "anonymizer_1_7b")
    assert a.verified and b.verified and a.intervals == b.intervals == ((8, 18),)
    assert s.record_counts(original, "toy", frozenset({"PERSON_NAME"}), a) == s.record_counts(
        original, "toy", frozenset({"PERSON_NAME"}), b)


@pytest.mark.parametrize("replacement", ["Mary Smith", "M", "A much longer name", ""])
def test_shared_text_and_replacement_length_do_not_change_selection(replacement):
    r = record(output=f"Contact {replacement} tomorrow.", anonymizer_replacements=[entry(replacement=replacement)])
    result = s.reconstruct(r, "anonymizer_1_7b")
    assert result.verified and result.intervals == ((8, 18),)


def test_token_overlap_and_exact_spans_are_separate():
    counts = s.score_intervals("Mary Jones", [(0, 10)], [(0, 1)])
    assert (counts["token_tp"], counts["token_fn"]) == (1, 1)
    assert (counts["span_tp"], counts["span_fp"], counts["span_fn"]) == (0, 1, 1)
    assert counts["span_overlap"] == 1 and counts["span_full"] == 0


def test_two_selections_cover_one_span_without_exact_match():
    counts = s.score_intervals("Mary Jones", [(0, 10)], [(0, 5), (5, 10)])
    assert counts["span_full"] == 1
    assert (counts["span_tp"], counts["span_fp"], counts["span_fn"]) == (0, 2, 1)


def test_nested_gold_is_counted_once_at_character_and_token_levels():
    counts = s.score_intervals("Mary Jones", [(0, 10), (0, 4), (0, 4)], [(0, 10)])
    assert counts["char_tp"] == 10 and counts["token_tp"] == 2
    assert counts["gold_spans"] == 2 and counts["span_tp"] == 1 and counts["span_fn"] == 1


def test_ignored_regions_and_gold_precedence():
    counts = s.score_intervals("Mary Jones X", [(0, 4)], [(0, 4), (5, 10)], [(0, 10)])
    assert counts["char_tp"] == 4 and counts["char_fp"] == 0 and counts["span_fp"] == 0
    counts = s.score_intervals("Mary Jones X", [(0, 4)], [(5, 12)], [(5, 10)])
    assert counts["char_fp"] == 2 and counts["span_fp"] == 1


def test_claimed_scope_does_not_turn_unclaimed_gold_into_false_positives():
    r = record()
    counts = s.record_counts(r, "toy", frozenset(), s.Selection(((8, 18),), "test", True))
    assert counts["char_fp"] == counts["token_fp"] == counts["span_fp"] == 0
    assert counts["gold_spans"] == 0


def test_unicode_offsets_and_punctuation():
    text = "😀 Mary e\u0301!"
    spans = source_tokens(text, "en")
    assert [text[a:b] for a, b in spans] == ["😀", "Mary", "e\u0301", "!"]
    assert spans[1] == (2, 6)


@pytest.mark.parametrize("text,language", [("你好世界。", "zh_cn"), ("สวัสดีครับ", "th"),
                                          ("مرحبا بالعالم!", "ar"), ("日本語です。", "ja")])
def test_multilingual_tokens_partition_nonwhitespace(text, language):
    spans = source_tokens(text, language)
    assert "".join(text[a:b] for a, b in spans) == text.replace(" ", "")
    assert len(spans) > 1


def test_incompatible_icu_fails_explicitly(monkeypatch):
    import icu
    tokenizer_info.cache_clear()
    with monkeypatch.context() as context:
        context.setattr(icu, "ICU_VERSION", "wrong")
        with pytest.raises(RuntimeError, match="requires ICU"):
            tokenizer_info()
    tokenizer_info.cache_clear()
    tokenizer_info()


def test_anonymizer_replay_is_longest_first_no_chaining_and_first_duplicate_wins():
    r = record(text="Mary Jones met Mary Jones and Mary", output="Mary met Mary and Joe",
               anonymizer_replacements=[entry(replacement="Mary"), entry(replacement="Wrong"), entry("Mary", "Joe")])
    result = s.reconstruct(r, "anonymizer_1_7b")
    assert result.verified and result.intervals == ((0, 10), (15, 25), (30, 34))


@pytest.mark.parametrize("scrubber,expected", [
    ("radar", True), ("radar_text", True), ("pii_radar", True), ("pii_radar_packed", True),
    ("pii_radar_multipersonal", True), ("openpipe_radar", False), ("presidio", False)])
def test_copy_gate_covers_every_radar_variant(scrubber, expected):
    assert s.uses_copy_gate(scrubber) is expected


def test_policy_info_hash_is_stable_within_a_generic_word_policy_and_differs_between_them(monkeypatch):
    from src.detection_bench.benchmarks.generic_tokens import (
        COUNT_GENERIC_WORDS, GENERIC_WORDS_ENV, IGNORE_GENERIC_WORDS)
    hashes = {}
    for policy in (COUNT_GENERIC_WORDS, IGNORE_GENERIC_WORDS):
        monkeypatch.setenv(GENERIC_WORDS_ENV, policy)
        first = s.policy_info()["code_sha256"]
        s.policy_info.cache_clear()
        assert s.policy_info()["code_sha256"] == first
        hashes[policy] = first
    assert hashes[COUNT_GENERIC_WORDS] != hashes[IGNORE_GENERIC_WORDS]
    monkeypatch.delenv(GENERIC_WORDS_ENV)
    assert s.policy_info()["code_sha256"] == hashes[COUNT_GENERIC_WORDS]


def test_identity_operation_logged_by_radar_is_selected_but_anonymizer_skips_it():
    r = record(output=record()["text"], radar_replacements=[entry(replacement="Mary Jones")])
    result = s.reconstruct(r, "radar")
    assert result.verified and result.intervals == ((8, 18),)
    r.pop("radar_replacements")
    r["anonymizer_replacements"] = [entry(replacement="Mary Jones")]
    assert s.reconstruct(r, "anonymizer_1_7b").intervals == ()


def test_repeated_identical_ledger_placement_is_ambiguous():
    r = record(text="Mary Mary", output="Mary Mary", openpipe_replacements=[entry("Mary", "Mary")])
    result = s.reconstruct(r, "openpipe_radar")
    assert not result.verified and result.reason == "ambiguous_ledger"


def test_ambiguous_adjacent_masks_are_estimates():
    r = record(text="abc", output="[MASKED_PERSON][MASKED_PERSON]")
    result = s.reconstruct(r, "pplx")
    assert not result.verified and result.reason == "ambiguous_masks"


def test_missing_gate_can_use_verified_ledger_but_not_fabricated_empty_gate():
    assert s.reconstruct(record(radar_replacements=[entry()]), "radar").evidence == "ordered_ledger_replay"
    result = s.reconstruct(record(), "radar")
    assert not result.verified and result.reason == "no_operation_evidence"


def test_source_gate_is_independent_of_ledger_rendering():
    r = record(radar_copy_probabilities=[[8, 12, 0.1], [12, 18, 0.1]], radar_replacements=[entry()])
    result = s.reconstruct(r, "radar")
    assert result.verified and result.evidence == "radar_source_gate"
    assert result.ledger_replay == "exact"
    r["scrubbed_text"] += " Extra prose."
    result = s.reconstruct(r, "radar")
    assert result.verified and result.intervals == ((8, 18),)
    assert result.reason == "" and result.ledger_replay == "ledger_replay_mismatch"


def test_reconstruction_does_not_read_gold():
    r = record(openpipe_replacements=[entry()])
    result = s.reconstruct(r, "openpipe_radar")
    r["spans"] = "intentionally invalid gold"
    assert s.reconstruct(r, "openpipe_radar") == result


def test_insertions_are_not_source_false_positives():
    result = s.estimate_edits("Mary", "Hello Mary", "en", "test")
    assert result.intervals == () and result.inserted_tokens == 1


def test_missing_output_is_unavailable():
    with pytest.raises(ValueError, match="missing_text_or_output"):
        s.reconstruct(record(output=None), "pplx")


def test_precision_suppressed_on_incomplete_gold_and_undefined_empty_scores():
    assert all(math.isnan(value) for value in s.rates({}).values())
    result = s.rates({"char_tp": 1, "char_fn": 1}, complete_gold=False)
    assert result["char_recall"] == 0.5
    assert math.isnan(result["char_precision"]) and math.isnan(result["char_f1"])


def write_file(tmp_path, scrubber, records):
    folder = tmp_path / "toy"
    folder.mkdir(exist_ok=True)
    path = folder / f"documents.{scrubber}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_cache_separation_invalidation_and_paired_population(tmp_path):
    masked = record(output="Contact [MASKED_PERSON] tomorrow.")
    estimated = record(sample_id="two", output="Completely changed prose")
    left = write_file(tmp_path, "pplx", [masked, estimated])
    right = write_file(tmp_path, "anonymizer_1_7b", [record(anonymizer_replacements=[entry()]),
                                                       record(sample_id="two", anonymizer_replacements=[entry()])])
    cache = tmp_path / "cache"
    a, b = s.evaluate_file(left, cache_dir=cache), s.evaluate_file(right, cache_dir=cache)
    assert a["records"] == {"verified": 1, "estimated": 1}
    assert s.evaluate_file(left, cache_dir=cache) == a
    assert list(s.paired_frame(a, b).shared_records) == [1, 1]
    sample = s.evaluate_file(left, cache_dir=cache, limit=1)
    assert sample["records_path"] != a["records_path"]
    frame = s.summary_frame([a])
    assert set(frame.track) == {"verified", "estimated"}
    assert all(frame.verified_share == 0.5)


def test_copy_threshold_only_invalidates_caches_that_consult_the_gate(tmp_path):
    cache = tmp_path / "cache"
    gated = write_file(tmp_path, "radar", [record(radar_copy_probabilities=[[8, 12, 0.5], [12, 18, 0.1]])])
    plain = write_file(tmp_path, "pplx", [record(output="Contact [MASKED_PERSON] tomorrow.")])
    before = {path: s.evaluate_file(path, cache_dir=cache) for path in (gated, plain)}
    after = {path: s.evaluate_file(path, cache_dir=cache, copy_threshold=0.9) for path in (gated, plain)}
    assert after[gated]["header"] != before[gated]["header"], (
        "The gate reading changes with the threshold, so its cache must not be reused")
    assert after[plain] == before[plain], (
        "A scrubber that never reads the gate keeps its cache across threshold changes")


def test_duplicate_ids_preserve_multiplicity_without_cross_pairing(tmp_path):
    a = record(output="Contact [MASKED_PERSON] tomorrow.")
    b = record(text="Other source.", output="Other source.", spans=[])
    left = write_file(tmp_path, "pplx", [a, b, a])
    right = write_file(tmp_path, "privacy_filter", [b, a, a])
    cache = tmp_path / "cache"
    first = s.evaluate_file(left, cache_dir=cache)
    second = s.evaluate_file(right, cache_dir=cache)
    assert first["duplicate_id_records"] == 2
    assert first["records"] == {"verified": 3}
    pair = s.paired_frame(first, second)
    assert list(pair.shared_records) == [3, 3]
    assert list(pair.char_tp) == [20, 20]


def test_literal_source_placeholders_are_not_assumed_to_be_operations():
    r = record(text="[MASKED_PERSON] met Mary", output="[MASKED_PERSON] met [MASKED_PERSON]")
    result = s.reconstruct(r, "pplx")
    assert not result.verified and result.reason == "source_contains_placeholders"


def test_paired_policies_must_match(tmp_path):
    path = write_file(tmp_path, "pplx", [record(output="Contact [MASKED_PERSON] tomorrow.")])
    first = s.evaluate_file(path, cache_dir=tmp_path / "cache")
    second = {**first, "header": {**first["header"], "version": -1}}
    with pytest.raises(ValueError, match="same metric"):
        s.paired_frame(first, second)


@pytest.mark.parametrize("output,ledger", [
    ("ContactMark Smith tomorrow.", [entry()]),
    ("Contact Mary Smith tomorrow.", [entry(replacement="Mary Smith")]),
    ("Contact X tomorrow.", "malformed"),
])
def test_gate_scores_surrogates_and_lossy_ledgers_without_diff(output, ledger):
    r = record(output=output, radar_copy_probabilities=[[7, 12, 0.1], [12, 19, 0.1]],
               radar_replacements=ledger)
    result = s.reconstruct(r, "radar_lora64")
    assert result.verified and result.intervals == ((8, 18),)
    counts = s.record_counts(r, "toy", frozenset({"PERSON_NAME"}), result)
    assert (counts["char_tp"], counts["char_fp"], counts["char_fn"]) == (10, 0, 0)


def test_gate_handles_unicode_fragment_ledger_and_repeated_source_names():
    r = record(text="😀 美咲 met 美咲", output="😀 Alex met 美咲", language="ja", spans=[],
               radar_copy_probabilities=[[2, 3, 0.1], [3, 4, 0.1]],
               radar_replacements=[entry("�咲", "Alex")])
    result = s.reconstruct(r, "radar_lora64")
    assert result.verified and result.intervals == ((2, 4),)
    assert result.ledger_replay == "ledger_replay_mismatch"
    r["spans"] = "invalid gold must not affect reconstruction"
    assert s.reconstruct(r, "radar_lora64") == result


@pytest.mark.parametrize("raw", [[], "[]"])
def test_explicit_empty_gate_is_valid_selection_evidence(raw):
    result = s.reconstruct(record(radar_copy_probabilities=raw), "radar")
    assert result.verified and result.intervals == ()
    assert result.ledger_replay == "missing_ledger"


@pytest.mark.parametrize("raw", [None, ""])
def test_missing_gate_is_not_empty_selection(raw):
    result = s.reconstruct(record(radar_copy_probabilities=raw), "radar")
    assert not result.verified


@pytest.mark.parametrize("raw", [[[8, 99, 0.1]], [[8, 12, float("nan")]],
                                 [[8, 12, -0.1]], [[8.5, 12, 0.1]],
                                 [[12, 18, 0.1], [8, 12, 0.1]], {}, "bad"])
def test_invalid_gate_does_not_become_verified(raw):
    result = s.reconstruct(record(radar_copy_probabilities=raw), "radar")
    assert not result.verified and result.reason == "invalid_radar_gate"


def test_source_gate_threshold_is_strict_and_storage_ceiling_is_checked():
    r = record(radar_copy_probabilities=[[8, 12, 0.5], [12, 18, 0.1]])
    assert s.reconstruct(r, "radar").intervals == ((13, 18),)
    assert s.reconstruct(r, "radar", copy_threshold=0.6).intervals == ((8, 18),)
    with pytest.raises(ValueError, match="copy threshold"):
        s.reconstruct(r, "radar", copy_threshold=1.0)


def test_gate_replay_diagnostics_are_separate_from_selection_failures(tmp_path):
    r = record(output="ContactMark Smith tomorrow.", radar_copy_probabilities=[[8, 18, 0.1]],
               radar_replacements=[entry()])
    path = write_file(tmp_path, "radar", [r])
    result = s.evaluate_file(path, cache_dir=tmp_path / "cache")
    assert result["records"] == {"verified": 1}
    assert result["failures"] == {}
    assert result["ledger_replay"] == {"ledger_replay_mismatch": 1}
    assert result["counts"]["verified"]["char_tp"] == 10


def test_all_types_includes_unsupported_and_unknown_gold_and_separates_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(s, 'claimed_scope', lambda *_: frozenset({'PERSON_NAME'}))
    r = record(text='Mary ZX QV', output='[MASKED_PERSON] [MASKED_PII] QV', spans=[
        {'start': 0, 'end': 4, 'label': 'PERSON_NAME', 'value': 'Mary'},
        {'start': 5, 'end': 7, 'label': 'CUSTOM_SECRET', 'value': 'ZX'},
        {'start': 8, 'end': 10, 'label': 'CUSTOM_SECRET', 'value': 'QV'}])
    path = write_file(tmp_path, 'pplx', [r])
    supported = s.evaluate_file(path, cache_dir=tmp_path / 'cache')
    all_types = s.evaluate_file(path, cache_dir=tmp_path / 'cache', supported_types_only=False)
    assert supported['counts']['verified']['char_tp'] == 4
    assert supported['counts']['verified']['char_fn'] == 0
    assert all_types['counts']['verified']['char_tp'] == 6
    assert all_types['counts']['verified']['char_fn'] == 2
    assert all_types['counts']['verified']['token_fn'] == 1
    assert all_types['counts']['verified']['span_fn'] == 1
    assert supported['records_path'] != all_types['records_path']
    assert s.evaluate_file(path, cache_dir=tmp_path / 'cache') == supported
    assert all_types['header']['kinds'] is None
    assert set(s.summary_frame([all_types]).evaluated_kinds) == {'ALL'}
    with pytest.raises(ValueError, match='same metric'):
        s.paired_frame(supported, all_types)
