"""Placeholder filling and span construction of the SPY adapter, without Faker or the network."""

import pytest

from src.detection_bench.pii_quality.adapters.spy import filled_text_and_spans, generate_samples, split_sizes


def test_split_sizes_matches_upstream_chunking():
    assert split_sizes(10, 3) == [4, 3, 3]
    assert split_sizes(3, 3) == [1, 1, 1]
    assert split_sizes(2, 3) == [1, 1, 0]


def test_single_word_value_replaces_the_placeholder_and_keeps_its_whitespace():
    tokens = ["I ", "am ", "<NAME>", ", ", "ok"]
    tags = ["O", "O", "B-NAME", "O", "O"]
    text, spans = filled_text_and_spans(tokens, tags, {"NAME": "Mary"})
    assert text == "I am Mary, ok"
    assert spans == [{"label": "NAME", "value": "Mary", "start": 5, "end": 9}]
    assert text[5:9] == "Mary"


def test_multi_word_value_spans_all_words_and_the_trailing_whitespace_survives():
    tokens = ["Hi ", "<NAME> ", ", ", "\n", "bye"]
    tags = ["O", "B-NAME", "O", "O", "O"]
    text, spans = filled_text_and_spans(tokens, tags, {"NAME": "Mary Jane Watson"})
    assert text == "Hi Mary Jane Watson , \nbye"
    (span,) = spans
    assert text[span["start"] : span["end"]] == "Mary Jane Watson"


def test_repeated_placeholders_of_one_type_share_the_row_value():
    tokens = ["<EMAIL>", " or ", "<EMAIL>", " work."]
    tags = ["B-EMAIL", "O", "B-EMAIL", "O"]
    text, spans = filled_text_and_spans(tokens, tags, {"EMAIL": "a@b.co"})
    assert text == "a@b.co or a@b.co work."
    assert [text[s["start"] : s["end"]] for s in spans] == ["a@b.co", "a@b.co"]


def test_types_without_a_value_pass_through_unchanged():
    tokens = ["Call ", "<PHONE_NUM>", " now"]
    tags = ["O", "B-PHONE_NUM", "O"]
    text, spans = filled_text_and_spans(tokens, tags, {})
    assert text == "Call <PHONE_NUM> now"
    assert spans == []


def test_generate_samples_draws_chunkwise_normalizes_whitespace_and_shuffles_deterministically():
    import random

    funcs = (lambda: "a  1", lambda: "b\t2")
    first = generate_samples(funcs, 4, random.Random(42))
    second = generate_samples(funcs, 4, random.Random(42))
    assert first == second, "the seeded shuffle makes the draw reproducible"
    assert sorted(first) == ["a 1", "a 1", "b 2", "b 2"], "chunk sizes are 2+2 and whitespace collapses"


@pytest.mark.parametrize("config", ["nope", "legal", "train"])
def test_adapter_rejects_unknown_configs(config):
    from src.detection_bench.pii_quality.adapters.spy import SpyAdapter

    with pytest.raises(ValueError):
        SpyAdapter(config=config)
