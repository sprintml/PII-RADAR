"""The anonymizer wrapper, exercised without loading a checkpoint.

The pure helpers (tool-call parsing, replacement application) are tested directly; the scrubber is
constructed through a patched ``__init__`` and its generation step returns canned completions, the
same pattern ``test_privacy_filter_detector.py`` uses.
"""

from __future__ import annotations

import json

import pytest

from src.detection_bench.pii_detect.anonymizer import (
    MODEL_1_7B,
    MODEL_4B,
    REPLACEMENTS_COLUMN,
    STATUS_COLUMN,
    UNMATCHED_COLUMN,
    Anonymizer1p7bScrubber,
    Anonymizer4bScrubber,
    AnonymizerScrubber,
    AnonymizerStatus,
    Generation,
    apply_replacements,
    parse_tool_call,
)

ORIGINAL = "Ana Lopez wrote to ana@example.com from 12 Oak Lane on 3 May 2024."


def _tool_call(
    pairs: list[tuple[str, str]],
    open_tag: str = "<|tool_call|>",
    close_tag: str | None = "</|tool_call|>",
) -> str:
    payload = json.dumps(
        {
            "name": "replace_entities",
            "arguments": {
                "replacements": [{"original": o, "replacement": r} for o, r in pairs]
            },
        }
    )
    return f"{open_tag}\n{payload}\n{close_tag or ''}"


# --- parse_tool_call -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("open_tag", "close_tag"),
    [("<|tool_call|>", "</|tool_call|>"), ("<tool_call>", "</tool_call>")],
)
def test_parse_accepts_both_tag_spellings(open_tag: str, close_tag: str) -> None:
    response = _tool_call([("Ana Lopez", "Mara Ortiz")], open_tag, close_tag)
    assert parse_tool_call(response) == [("Ana Lopez", "Mara Ortiz")]


def test_parse_tolerates_missing_closing_tag() -> None:
    response = _tool_call([("Ana Lopez", "Mara Ortiz")], close_tag=None)
    assert parse_tool_call(response) == [("Ana Lopez", "Mara Ortiz")]


def test_parse_strips_think_block_and_keeps_empty_list() -> None:
    response = "<think>\n\n</think>\n\n" + _tool_call([])
    assert parse_tool_call(response) == []


def test_parse_returns_none_without_tag() -> None:
    assert parse_tool_call("Sure! Here is the anonymized text: ...") is None


def test_parse_returns_none_on_bad_json() -> None:
    assert (
        parse_tool_call(
            '<tool_call>\n{"name": "replace_entities", "arguments": {"replacements": [{"orig'
        )
        is None
    )


def test_parse_returns_none_on_wrong_tool_or_shape() -> None:
    wrong_tool = (
        '<tool_call>{"name": "other", "arguments": {"replacements": []}}</tool_call>'
    )
    assert parse_tool_call(wrong_tool) is None
    non_string = '<tool_call>{"name": "replace_entities", "arguments": {"replacements": [{"original": 1, "replacement": "x"}]}}</tool_call>'
    assert parse_tool_call(non_string) is None


# --- apply_replacements ----------------------------------------------------------------------


def test_apply_longest_original_wins_over_its_substring() -> None:
    text, unmatched = apply_replacements(
        ORIGINAL, [("Ana", "Eva"), ("Ana Lopez", "Mara Ortiz")]
    )
    assert text.startswith("Mara Ortiz wrote")
    assert "Eva" not in text
    # "Ana" on its own never matches once the longer alternative consumed it.
    assert unmatched == 1


def test_apply_does_not_chain_replacements() -> None:
    text, unmatched = apply_replacements("A met B.", [("A", "B"), ("B", "C")])
    assert text == "B met C."
    assert unmatched == 0


def test_apply_first_mapping_wins_for_duplicate_originals() -> None:
    text, _ = apply_replacements("Ana and Ana.", [("Ana", "Eva"), ("Ana", "Mia")])
    assert text == "Eva and Eva."


def test_apply_skips_empty_and_identity_pairs_and_counts_unmatched() -> None:
    text, unmatched = apply_replacements(
        ORIGINAL, [("", "x"), ("Ana Lopez", "Ana Lopez"), ("Zed", "Zoe")]
    )
    assert text == ORIGINAL
    assert unmatched == 1


def test_apply_handles_regex_metacharacters_literally() -> None:
    text, unmatched = apply_replacements(
        "Mail ana@example.com (home).",
        [("ana@example.com", "eva@sample.org"), ("(home)", "(work)")],
    )
    assert text == "Mail eva@sample.org (work)."
    assert unmatched == 0


# --- scrubber with a stubbed generator ------------------------------------------------------


def _fake_init(
    self: AnonymizerScrubber, model_name: str = MODEL_1_7B, **kwargs: object
) -> None:
    from src.detection_bench.pii_detect.anonymizer import _name_for_model

    self._model_name = model_name
    self._name = _name_for_model(model_name)
    self._temperature = kwargs.get("temperature", 0.3)
    self._top_p = kwargs.get("top_p", 0.9)
    self._seed = kwargs.get("seed", 0)
    self._max_tokens = 2048
    self._max_model_len = 16384
    self._backend = "stub"


@pytest.fixture
def make_scrubber(monkeypatch):
    """Build a scrubber whose generation returns canned completions in prompt order."""

    def _make(completions: list[Generation], cls=AnonymizerScrubber, **kwargs):
        monkeypatch.setattr(AnonymizerScrubber, "__init__", _fake_init)
        scrubber = cls(**kwargs)
        calls: list[list[str]] = []

        def _generate(prompts: list[str]) -> list[Generation]:
            calls.append(list(prompts))
            return completions[: len(prompts)]

        scrubber._generate = _generate
        # Prompt formatting normally goes through the tokenizer; the stub keeps the text so
        # the budget check and prompt count still run.
        scrubber._format_prompt = lambda text: text
        scrubber._count_tokens = lambda prompt: len(prompt.split())
        scrubber.calls = calls
        return scrubber

    return _make


def test_ok_status_applies_pairs(make_scrubber) -> None:
    scrubber = make_scrubber(
        [
            Generation(
                _tool_call(
                    [
                        ("Ana Lopez", "Mara Ortiz"),
                        ("ana@example.com", "mara@sample.org"),
                    ]
                ),
                False,
            )
        ]
    )
    [result] = scrubber.anonymize_batch([ORIGINAL])
    assert result.status is AnonymizerStatus.OK
    assert "Ana Lopez" not in result.text and "ana@example.com" not in result.text
    assert result.text.endswith("on 3 May 2024.")
    assert result.n_unmatched == 0
    assert "[MASKED_" not in result.text


def test_empty_list_is_no_pii_and_keeps_text(make_scrubber) -> None:
    scrubber = make_scrubber([Generation(_tool_call([]), False)])
    [result] = scrubber.anonymize_batch(["Nothing personal here."])
    assert result.status is AnonymizerStatus.NO_PII
    assert result.text == "Nothing personal here."


def test_no_tool_call_fails_open_with_status(make_scrubber) -> None:
    scrubber = make_scrubber([Generation("I cannot help with that.", False)])
    [result] = scrubber.anonymize_batch([ORIGINAL])
    assert result.status is AnonymizerStatus.NO_TOOL_CALL
    assert result.text == ORIGINAL


def test_bad_json_is_distinguished_from_no_tag(make_scrubber) -> None:
    scrubber = make_scrubber(
        [Generation('<tool_call>{"name": "replace_entities", "arguments": {', False)]
    )
    [result] = scrubber.anonymize_batch([ORIGINAL])
    assert result.status is AnonymizerStatus.BAD_JSON
    assert result.text == ORIGINAL


def test_truncated_generation_applies_parsed_pairs_but_flags(make_scrubber) -> None:
    scrubber = make_scrubber(
        [Generation(_tool_call([("Ana Lopez", "Mara Ortiz")], close_tag=None), True)]
    )
    [result] = scrubber.anonymize_batch([ORIGINAL])
    assert result.status is AnonymizerStatus.TRUNCATED
    assert result.text.startswith("Mara Ortiz")


def test_blank_and_overlong_texts_skip_generation(make_scrubber) -> None:
    scrubber = make_scrubber(
        [Generation(_tool_call([("Ana Lopez", "Mara Ortiz")]), False)]
    )
    too_long = " ".join(["word"] * 20000)
    results = scrubber.anonymize_batch(["", too_long, ORIGINAL])
    assert [r.status for r in results] == [
        AnonymizerStatus.NO_PII,
        AnonymizerStatus.PROMPT_TOO_LONG,
        AnonymizerStatus.OK,
    ]
    assert results[1].text == too_long
    assert scrubber.calls == [[ORIGINAL]]


def test_order_preserved_across_batch(make_scrubber) -> None:
    scrubber = make_scrubber(
        [
            Generation(_tool_call([("first", "1st")]), False),
            Generation(_tool_call([("second", "2nd")]), False),
        ]
    )
    assert scrubber.scrub_batch(["the first", "the second"]) == ["the 1st", "the 2nd"]


def test_scrub_batch_detailed_columns(make_scrubber) -> None:
    scrubber = make_scrubber(
        [Generation(_tool_call([("Ana Lopez", "Mara Ortiz"), ("Zed", "Zoe")]), False)]
    )
    texts, columns = scrubber.scrub_batch_detailed([ORIGINAL])
    assert texts[0].startswith("Mara Ortiz")
    assert columns[STATUS_COLUMN] == ["ok"]
    assert columns[UNMATCHED_COLUMN] == [1]
    assert json.loads(columns[REPLACEMENTS_COLUMN][0]) == [
        {"original": "Ana Lopez", "replacement": "Mara Ortiz"},
        {"original": "Zed", "replacement": "Zoe"},
    ]


def test_size_subclasses_pick_model_and_name(make_scrubber) -> None:
    small = make_scrubber([], cls=Anonymizer1p7bScrubber)
    large = make_scrubber([], cls=Anonymizer4bScrubber)
    assert (small.model_name, small.name) == (MODEL_1_7B, "anonymizer_1_7b")
    assert (large.model_name, large.name) == (MODEL_4B, "anonymizer_4b")
    assert "." not in small.name and "." not in large.name


def test_cache_key_encodes_model_and_sampling(make_scrubber) -> None:
    default = make_scrubber([], cls=Anonymizer1p7bScrubber)
    greedy = make_scrubber([], cls=Anonymizer1p7bScrubber, temperature=0.0, seed=7)
    other_model = make_scrubber([], cls=Anonymizer4bScrubber)
    assert default.cache_key != greedy.cache_key
    assert default.cache_key != other_model.cache_key
    assert "t0.3" in default.cache_key and "seed0" in default.cache_key


def test_identity_only_pairs_are_flagged(make_scrubber) -> None:
    scrubber = make_scrubber(
        [
            Generation(
                _tool_call(
                    [("Ana Lopez", "Ana Lopez"), ("12 Oak Lane", "12 Oak Lane")]
                ),
                False,
            )
        ]
    )
    [result] = scrubber.anonymize_batch([ORIGINAL])
    assert result.status is AnonymizerStatus.IDENTITY_ONLY
    assert result.text == ORIGINAL
    assert len(result.replacements) == 2
