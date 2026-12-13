"""Surrogate counters: relation flags in the radar pass, the pooled surrogates and the gold reference counters."""

import json
from collections import Counter

import pytest

from src.detection_bench.benchmarks.radar import (
    PLACEHOLDER,
    REGENERATED,
    SAME_SHAPE,
    SHARED_TOKEN,
    coarse_shape,
    surrogate_relations,
)
from src.detection_bench.benchmarks.variety import (
    gold_counters,
    gold_counters_cache_path,
    gold_counters_or_load,
    pooled_counters,
    surrogate_counters,
)


@pytest.mark.parametrize(
    ("value", "surrogate", "expected"),
    [
        ("Mary Jones", "Alex Jones", (SAME_SHAPE, SHARED_TOKEN)),
        ("Mary Jones", "Alex Carter", (SAME_SHAPE,)),
        ("Mary Jones", "Alexander Carter", (SAME_SHAPE,)),
        ("Mary Jones", "Mary-Ann Jones", (SHARED_TOKEN,)),
        ("mary@example.com", "alex@example.com", (SAME_SHAPE, SHARED_TOKEN)),
        ("mary@example.com", "a.b@other.org", ()),
        ("555-123-4567", "555-987-6543", (SAME_SHAPE,)),
        ("12 Oak Street", "9 Elm Road", (SAME_SHAPE,)),
        ("12 Oak Street", "44 Oak Street", (SAME_SHAPE, SHARED_TOKEN)),
        ("2024-01-02", "January 2, 2024", ()),
    ],
)
def test_surrogate_relations(value, surrogate, expected):
    assert surrogate_relations(value, surrogate) == expected


def test_coarse_shape_collapses_runs():
    assert coarse_shape("12 Oak  Street") == "D A A" and coarse_shape("a.b@x.org") == "A.A@A.A"


def test_short_words_and_tlds_do_not_count_as_shared():
    assert SHARED_TOKEN not in surrogate_relations("a.b@x.com", "c.d@y.com")
    assert SHARED_TOKEN not in surrogate_relations("Al Bo", "Al Cy")


def _result(benchmark, scrubber, surrogates):
    return {"benchmark": benchmark, "scrubber": scrubber, "span_eval": {"radar": {"surrogates": surrogates}}}


RADAR_A = {
    f"PERSON_NAME|{REGENERATED}|Alex Carter": 3,
    f"PERSON_NAME|{REGENERATED}|Sam Lee": 1,
    f"PERSON_NAME|{PLACEHOLDER}|[Name]": 2,
    f"EMAIL|{REGENERATED}|alex@example.com": 2,
    f"EMAIL|{REGENERATED}|sam.lee@acme.org": 1,
}
RESULTS = [
    _result("spy_legal", "anonymizer_4b", RADAR_A),
    _result("spy_medical", "anonymizer_4b", {f"PERSON_NAME|{REGENERATED}|Alex Carter": 2}),
    {"benchmark": "spy_legal", "scrubber": "presidio", "span_eval": {}},
]


def test_surrogate_counters_split_by_outcome():
    counters = surrogate_counters({"surrogates": RADAR_A})
    assert counters["PERSON_NAME"] == Counter({"Alex Carter": 3, "Sam Lee": 1, "[Name]": 2})
    regenerated = surrogate_counters({"surrogates": RADAR_A}, (REGENERATED,))
    assert regenerated["PERSON_NAME"] == Counter({"Alex Carter": 3, "Sam Lee": 1})


def test_pooled_counters_sum_the_benchmarks_and_skip_files_without_surrogates():
    pooled = pooled_counters(RESULTS)
    assert set(pooled) == {("anonymizer_4b", "PERSON_NAME"), ("anonymizer_4b", "EMAIL")}
    assert pooled[("anonymizer_4b", "PERSON_NAME")] == Counter({"Alex Carter": 5, "Sam Lee": 1, "[Name]": 2})
    assert pooled_counters(RESULTS, (PLACEHOLDER,)) == {("anonymizer_4b", "PERSON_NAME"): Counter({"[Name]": 2})}


def test_gold_counters_count_spans_and_documents(tmp_path):
    documents = tmp_path / "spy_legal" / "documents.jsonl"
    documents.parent.mkdir()
    documents.write_text(
        "\n".join(
            [
                json.dumps({"spans": [{"label": "PERSON_NAME", "value": "Sam Lee"}, {"label": "PERSON_NAME", "value": "Sam Lee"}]}),
                json.dumps({"spans": [{"label": "PERSON_NAME", "value": "Sam Lee"}, {"label": "EMAIL", "value": "x@y.com"}]}),
                json.dumps({"spans": []}),
            ]
        )
        + "\n"
    )
    counters = gold_counters("spy_legal", benchmarks_dir=tmp_path)
    assert counters.values["PERSON_NAME"] == Counter({"Sam Lee": 3}), "spans"
    assert counters.docs["PERSON_NAME"] == Counter({"Sam Lee": 2}), "a value twice in one document is one document"
    assert counters.docs["EMAIL"] == Counter({"x@y.com": 1})


def test_gold_counters_or_load_caches_on_the_documents_stamp(tmp_path, monkeypatch):
    import src.detection_bench.benchmarks.variety as variety_module

    documents = tmp_path / "spy_legal" / "documents.jsonl"
    documents.parent.mkdir()
    documents.write_text(json.dumps({"spans": [{"label": "PERSON_NAME", "value": "Sam Lee"}]}) + "\n")
    cache_dir = tmp_path / "cache"
    first = gold_counters_or_load("spy_legal", benchmarks_dir=tmp_path, cache_dir=cache_dir)
    assert first == gold_counters("spy_legal", benchmarks_dir=tmp_path)
    assert gold_counters_cache_path("spy_legal", cache_dir).exists()
    monkeypatch.setattr(variety_module, "gold_counters", lambda *args, **kwargs: pytest.fail("recomputed on a hit"))
    assert gold_counters_or_load("spy_legal", benchmarks_dir=tmp_path, cache_dir=cache_dir) == first
    monkeypatch.undo()
    documents.write_text(json.dumps({"spans": [{"label": "EMAIL", "value": "x@y.com"}]}) + "\n")
    recomputed = gold_counters_or_load("spy_legal", benchmarks_dir=tmp_path, cache_dir=cache_dir)
    assert recomputed.values == {"EMAIL": Counter({"x@y.com": 1})}, "a rewritten export invalidates the cache"
    assert gold_counters_or_load("spy_legal", benchmarks_dir=tmp_path, cache_dir=cache_dir, force=True) == recomputed
