"""The prompted-LLM surrogate twin: masker records in, ledger-carrying rewriter records out."""

from __future__ import annotations

import json

import pytest

from src.detection_bench.commands.derive_llm_surrogates import TwinError, default_output, twin_name, twin_record
from src.detection_bench.pii_detect.prompted_llm import (
    REPLACEMENTS_COLUMN,
    Entity,
    LlmStatus,
    PromptedResult,
    mask_entities,
    side_columns,
    unchanged_result,
)

TEXT = "Ana Lopez (ana@example.com) wrote to Ben Ode. Ana Lopez signed."


def _masker_record(entities: tuple[Entity, ...]) -> dict[str, object]:
    masked, spans, unmatched = mask_entities(TEXT, entities, "gemma4_e4b")
    result = PromptedResult(masked, LlmStatus.OK, entities, spans, unmatched, "google/gemma-4-E4B-it")
    columns = side_columns([result])
    return {"sample_id": "s1", "text": TEXT, "scrubbed_text": masked, **{k: v[0] for k, v in columns.items()}}


def test_twin_swaps_in_replacements_and_replays_exactly():
    record = _masker_record(
        (
            Entity("Ana Lopez", "NAME", "Eva Stone"),
            Entity("ana@example.com", "EMAIL", "eva@example.org"),
            Entity("Ben Ode", "NAME", "Ben Ode"),
        )
    )
    row, unchanged, verdict = twin_record(record)
    assert row["scrubbed_text"] == "Eva Stone (eva@example.org) wrote to Ben Ode. Eva Stone signed."
    assert unchanged == 1
    assert verdict == "verified"
    ledger = json.loads(row[REPLACEMENTS_COLUMN])
    assert [entry["original"] for entry in ledger] == ["Ana Lopez", "ana@example.com", "Ana Lopez"]
    assert ledger[1] == {
        "original": "ana@example.com",
        "replacement": "eva@example.org",
        "tag": "EMAIL",
        "pii_type": "EMAIL_ADDRESS",
    }


def test_twin_of_a_failed_document_is_the_unchanged_text():
    columns = side_columns([unchanged_result(TEXT, LlmStatus.API_ERROR, "m")])
    record = {"text": TEXT, "scrubbed_text": TEXT, **{k: v[0] for k, v in columns.items()}}
    row, unchanged, verdict = twin_record(record)
    assert row["scrubbed_text"] == TEXT
    assert (unchanged, verdict) == (0, "unchanged")
    assert json.loads(row[REPLACEMENTS_COLUMN]) == []


def test_twin_refuses_spans_that_do_not_match_the_masked_text():
    record = _masker_record((Entity("Ana Lopez", "NAME", "Eva Stone"),))
    record["scrubbed_text"] = TEXT
    with pytest.raises(TwinError):
        twin_record(record)


def test_twin_naming(tmp_path):
    assert twin_name("qwen38_27b") == "qwen38_27b_replace"
    path = tmp_path / "spy_legal" / "documents.gemma4_e4b.jsonl"
    assert default_output(path) == tmp_path / "spy_legal" / "documents.gemma4_e4b_replace.jsonl"


def test_mask_coverage_verifies_the_masker_the_twin_and_shinrai():
    from src.detection_bench.benchmarks.selection import reconstruct
    from src.detection_bench.pii_detect.prompted_llm import ledger_json, parse_shinrai

    record = _masker_record((Entity("Ana Lopez", "NAME", "Eva Stone"), Entity("Ben Ode", "NAME", "Max Roe")))
    masker = reconstruct(record, "gemma4_e4b", scoring_policy="mask_coverage")
    assert (masker.evidence, masker.verified) == ("placeholder_replay", True)
    assert masker.intervals == ((0, 9), (37, 44), (46, 55))
    twin, _, _ = twin_record(record)
    selection = reconstruct(twin, "gemma4_e4b_replace", scoring_policy="mask_coverage")
    assert (selection.evidence, selection.verified) == ("rewriter_masks:verified_replay", True)
    answer = "Eva Stone (ana@example.com) wrote to Ben Ode. Eva Stone signed.\n\n— 2 entities (5 ms) —\n" + "".join(
        "• PERSON: Ana Lopez → Eva Stone (model, 0.99)\n" for _ in range(2)
    )
    shinrai = parse_shinrai(TEXT, answer, "alias-anonymizer")
    row = {"text": TEXT, "scrubbed_text": shinrai.text, REPLACEMENTS_COLUMN: ledger_json(shinrai.ledger)}
    selection = reconstruct(row, "shinrai_pii", scoring_policy="mask_coverage")
    assert (selection.evidence, selection.verified) == ("rewriter_masks:verified_replay", True)
