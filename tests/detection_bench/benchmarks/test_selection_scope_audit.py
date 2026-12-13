import json

import pytest

from src.detection_bench.benchmarks import selection
from src.detection_bench.benchmarks import selection_scope_audit as audit


def test_all_types_includes_unknown_labels_and_gold_wins_ignored_overlap():
    record = {"text": "Mary Q", "spans": [
        {"start": 0, "end": 4, "label": "PERSON_NAME"},
        {"start": 5, "end": 6, "label": "UNKNOWN_TYPE"}],
        "ignore_spans": [{"start": 4, "end": 6}]}
    scoped = audit.character_counts(record, [(0, 6)], {"PERSON_NAME"})
    raw = audit.character_counts(record, [(0, 6)])
    assert scoped["gold_chars"] == scoped["char_tp"] == 4
    assert raw["gold_chars"] == raw["char_tp"] == 5
    assert raw["char_fp"] == 0


def test_audit_same_predictions_distinguishes_scope_cleanup_and_population(tmp_path, monkeypatch):
    folder = tmp_path / "nemotron_test"
    folder.mkdir()
    path = folder / "documents.pplx.jsonl"
    record = {"text": "Mary XX", "spans": [
        {"start": 0, "end": 4, "label": "PERSON_NAME"},
        {"start": 5, "end": 7, "label": "UNKNOWN_TYPE"}], "ignore_spans": []}
    path.write_text("\n".join(json.dumps({**record, "verified": v}) for v in (True, False)))
    monkeypatch.setattr(audit, "claimed_scope", lambda *args: {"PERSON_NAME"})
    monkeypatch.setattr(audit, "anchor_record", lambda r, b: (
        {**r, "spans": [r["spans"][0], {**r["spans"][1], "end": 6}]}, {}))
    monkeypatch.setattr(selection, "reconstruct", lambda r, s, **kw:
                        selection.Selection(((0, 4),), "test", r["verified"]))
    cache = tmp_path / "cache"
    result = audit.evaluate_file(path, cache_dir=cache)
    frame = audit.summary_frame([result]).set_index(["policy", "track"])
    assert frame.loc[("claimed_anchored", "verified"), "char_recall"] == 1
    assert frame.loc[("all_anchored", "verified"), "char_recall"] == 4 / 5
    row = frame.loc[("all_raw", "verified")]
    assert row.char_recall == 4 / 6
    assert row.full_recall_lower == 4 / 12
    assert row.full_recall_upper == 10 / 12
    assert frame.loc[("all_raw", "estimated"), "records"] == 1
    # A valid cache must avoid reconstruction entirely.
    monkeypatch.setattr(selection, "reconstruct", lambda *args, **kw: pytest.fail("cache miss"))
    assert audit.evaluate_file(path, cache_dir=cache)["header"] == result["header"]


def test_character_audit_matches_existing_character_metric():
    record = {"text": "Mary and XX", "spans": [
        {"start": 0, "end": 4, "label": "PERSON_NAME"}], "ignore_spans": []}
    counts = audit.character_counts(record, [(0, 2), (9, 11)])
    existing = selection.score_intervals(record["text"], [(0, 4)], [(0, 2), (9, 11)])
    for key in ("char_tp", "char_fp", "char_fn", "gold_spans"):
        assert counts[key] == existing[key]


def test_invalid_annotations_fail_instead_of_changing_population():
    with pytest.raises(ValueError, match="Invalid"):
        audit.character_counts({"text": "X", "spans": [
            {"start": 0, "end": 2, "label": "UNKNOWN_TYPE"}]}, [])
