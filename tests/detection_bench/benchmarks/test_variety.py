"""Surrogate variety: relation flags in the radar pass, the concentration statistics and the frames."""

import json
import math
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
    GENERIC_RE_BY_KIND,
    GOLD,
    VARIETY_COLUMNS,
    GoldCounters,
    cross_person_frame,
    email_domain_frame,
    generic_frame,
    generic_share,
    gold_counters,
    gold_counters_cache_path,
    gold_counters_or_load,
    gold_value_counter,
    gold_variety_frame,
    ledger_variety_frame,
    pooled_cross_person_frame,
    pooled_gold_variety_frame,
    pooled_variety_frame,
    relation_frame,
    surrogate_counters,
    surrogate_doc_counts,
    top_surrogates_frame,
    variety_frame,
    variety_stats,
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


def test_variety_stats_on_a_concentrated_distribution():
    stats = variety_stats(Counter({"Alex Carter": 6, "Sam Lee": 2, "Ivy Chen": 1, "Bo Li": 1}), {"Alex Carter": 3, "Sam Lee": 1})
    assert stats["n"] == 10 and stats["distinct"] == 4
    assert stats["distinct_ratio"] == 0.4
    assert stats["top1_share"] == 0.6 and stats["top1"] == "Alex Carter"
    assert stats["top10_share"] == 1.0
    assert stats["repeat_share"] == 0.8
    assert stats["multi_doc_share"] == 0.6, "only Alex Carter is used in several documents"
    assert 0 < stats["normalized_entropy"] < 1
    assert 1 < stats["effective_values"] < 4


def test_variety_stats_on_uniform_and_empty_distributions():
    uniform = variety_stats(Counter({"a": 1, "b": 1, "c": 1}))
    assert uniform["distinct_ratio"] == 1.0 and uniform["repeat_share"] == 0.0
    assert uniform["normalized_entropy"] == pytest.approx(1.0) and uniform["effective_values"] == pytest.approx(3.0)
    assert math.isnan(uniform["multi_doc_share"]), "no document counts given"
    single = variety_stats(Counter({"a": 5}))
    assert single["normalized_entropy"] == 0.0 and single["top1_share"] == 1.0
    empty = variety_stats(Counter())
    assert empty["n"] == 0 and math.isnan(empty["distinct_ratio"])


def _radar(surrogates, docs, relations=None, outcomes=None, ledger=None):
    return {
        "surrogates": surrogates,
        "surrogate_docs": docs,
        "relations": relations or {},
        "outcomes": outcomes or {},
        "ledger_pairs": sum((ledger or {}).values()),
        "ledger_replacements": ledger or {},
    }


def _result(benchmark, scrubber, radar):
    return {
        "benchmark": benchmark,
        "dataset": benchmark,
        "data_type": "test",
        "scrubber": scrubber,
        "file": f"documents.{scrubber}.jsonl",
        "span_eval": {"radar": radar},
    }


RADAR_A = _radar(
    surrogates={
        f"PERSON_NAME|{REGENERATED}|Alex Carter": 3,
        f"PERSON_NAME|{REGENERATED}|Sam Lee": 1,
        f"PERSON_NAME|{PLACEHOLDER}|[Name]": 2,
        f"EMAIL|{REGENERATED}|alex@example.com": 2,
        f"EMAIL|{REGENERATED}|sam.lee@acme.org": 1,
    },
    docs={"PERSON_NAME|Alex Carter": 2, "PERSON_NAME|Sam Lee": 1, "PERSON_NAME|[Name]": 2, "EMAIL|alex@example.com": 2,
          "EMAIL|sam.lee@acme.org": 1},
    relations={f"PERSON_NAME|{SAME_SHAPE}": 4, f"PERSON_NAME|{SHARED_TOKEN}": 1, f"EMAIL|{SAME_SHAPE}": 1},
    outcomes={f"PERSON_NAME|{REGENERATED}": 4, f"PERSON_NAME|{PLACEHOLDER}": 2, f"EMAIL|{REGENERATED}": 3},
    ledger={"Alex Carter": 3, "Sam Lee": 1, "Greenfield Art Institute": 1, "alex@example.com": 2},
)
RADAR_B = _radar(
    surrogates={f"PERSON_NAME|{REGENERATED}|Alex Carter": 2},
    docs={"PERSON_NAME|Alex Carter": 2},
    outcomes={f"PERSON_NAME|{REGENERATED}": 2},
)
RESULTS = [_result("spy_legal", "anonymizer_4b", RADAR_A), _result("spy_medical", "anonymizer_4b", RADAR_B)]


def test_surrogate_counters_split_by_outcome():
    counters = surrogate_counters(RADAR_A)
    assert counters["PERSON_NAME"] == Counter({"Alex Carter": 3, "Sam Lee": 1, "[Name]": 2})
    assert surrogate_counters(RADAR_A, (REGENERATED,))["PERSON_NAME"] == Counter({"Alex Carter": 3, "Sam Lee": 1})
    assert surrogate_doc_counts(RADAR_A)["EMAIL"] == Counter({"alex@example.com": 2, "sam.lee@acme.org": 1})


def test_variety_frame_per_file_and_pooled():
    per_file = variety_frame(RESULTS).set_index(["benchmark", "label"])
    assert per_file.loc[("spy_legal", "PERSON_NAME"), "n"] == 6
    assert per_file.loc[("spy_legal", "PERSON_NAME"), "top1"] == "Alex Carter"
    assert per_file.loc[("spy_legal", "EMAIL"), "multi_doc_share"] == pytest.approx(2 / 3)
    pooled = pooled_variety_frame(RESULTS).set_index(["scrubber", "label"])
    assert pooled.loc[("anonymizer_4b", "PERSON_NAME"), "n"] == 8
    assert pooled.loc[("anonymizer_4b", "PERSON_NAME"), "top1_share"] == pytest.approx(5 / 8)
    assert pooled.loc[("anonymizer_4b", "PERSON_NAME"), "multi_doc_share"] == pytest.approx(7 / 8)


def test_placeholder_share_is_over_all_surrogate_spans():
    per_file = variety_frame(RESULTS).set_index(["benchmark", "label"])
    assert per_file.loc[("spy_legal", "PERSON_NAME"), "placeholder_share"] == pytest.approx(2 / 6)
    assert per_file.loc[("spy_legal", "EMAIL"), "placeholder_share"] == 0.0
    pooled = pooled_variety_frame(RESULTS).set_index(["scrubber", "label"])
    assert pooled.loc[("anonymizer_4b", "PERSON_NAME"), "placeholder_share"] == pytest.approx(2 / 8)
    assert list(pooled.reset_index().columns) == ["scrubber", "label", *VARIETY_COLUMNS]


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
    assert gold_value_counter("spy_legal", benchmarks_dir=tmp_path) == counters.values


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


def test_pooled_gold_variety_frame_pools_values_and_documents():
    gold = {
        "spy_legal": GoldCounters(
            values={"PERSON_NAME": Counter({"Sam Lee": 2, "Paul Acosta": 1})},
            docs={"PERSON_NAME": Counter({"Sam Lee": 1, "Paul Acosta": 1})},
        ),
        "spy_medical": GoldCounters(
            values={"PERSON_NAME": Counter({"Sam Lee": 1}), "EMAIL": Counter({"x@y.com": 1})},
            docs={"PERSON_NAME": Counter({"Sam Lee": 1}), "EMAIL": Counter({"x@y.com": 1})},
        ),
    }
    frame = pooled_gold_variety_frame(gold).set_index(["scrubber", "label"])
    assert list(frame.reset_index().columns) == ["scrubber", "label", *VARIETY_COLUMNS]
    row = frame.loc[(GOLD, "PERSON_NAME")]
    assert row["n"] == 4 and row["distinct"] == 2 and row["top1"] == "Sam Lee"
    assert row["multi_doc_share"] == pytest.approx(3 / 4), "Sam Lee stands in a legal and a medical document"
    assert math.isnan(row["placeholder_share"])
    assert frame.loc[(GOLD, "EMAIL"), "multi_doc_share"] == 0.0


def test_top_surrogates_frame_ranks_pooled_values():
    top = top_surrogates_frame(RESULTS, top=2)
    names = top.loc[top.label == "PERSON_NAME"].set_index("rank")
    assert list(names.surrogate) == ["Alex Carter", "[Name]"]
    assert names.loc[1, "spans"] == 5 and names.loc[1, "documents"] == 4
    assert names.loc[1, "share"] == pytest.approx(5 / 8)


def test_relation_frame_shares_are_over_regenerated_spans():
    frame = relation_frame(RESULTS).set_index(["benchmark", "label"])
    row = frame.loc[("spy_legal", "PERSON_NAME")]
    assert row.regenerated == 4 and row[f"{SAME_SHAPE}_share"] == 1.0 and row[f"{SHARED_TOKEN}_share"] == 0.25
    assert frame.loc[("spy_medical", "PERSON_NAME"), f"{SAME_SHAPE}_share"] == 0.0


def test_generic_fingerprints():
    assert generic_share(Counter({"alex@example.com": 2, "sam.lee@acme.org": 1}), "EMAIL") == pytest.approx(2 / 3)
    assert generic_share(Counter({"555-123-4567": 1, "212-555-0100": 1, "+44 20 7946 0958": 2}), "PHONE") == 0.5
    assert math.isnan(generic_share(Counter({"x": 1}), "ORGANIZATION"))
    assert GENERIC_RE_BY_KIND["PERSON_NAME"].search("Mr. John Smith") and not GENERIC_RE_BY_KIND["PERSON_NAME"].search("John Carter")
    frame = generic_frame(RESULTS).set_index(["scrubber", "label"])
    assert frame.loc[("anonymizer_4b", "EMAIL"), "generic_share"] == pytest.approx(2 / 3)
    assert ("anonymizer_4b", "PERSON_NAME") in frame.index and frame.loc[("anonymizer_4b", "PERSON_NAME"), "generic_share"] == 0.0


def test_email_domain_frame():
    domains = email_domain_frame(RESULTS).set_index("rank")
    assert domains.loc[1, "domain"] == "example.com" and domains.loc[1, "share"] == pytest.approx(2 / 3)
    assert int(domains.loc[1, "distinct_domains"]) == 2


def test_ledger_variety_frame_counts_every_replacement():
    frame = ledger_variety_frame(RESULTS)
    assert len(frame) == 1, "the second file has no ledger"
    row = frame.iloc[0]
    assert row.pairs == 7 and row.distinct == 4 and row.top1_share == pytest.approx(3 / 7)
    assert "'Alex Carter' 3" in row.top5


def test_cross_person_share_and_gold_reference():
    gold = {"spy_legal": {"PERSON_NAME": Counter({"Sam Lee": 1, "Paul Acosta": 1}), "EMAIL": Counter({"x@y.com": 1})}}
    frame = cross_person_frame(RESULTS, gold).set_index(["benchmark", "label"])
    assert frame.loc[("spy_legal", "PERSON_NAME"), "gold_hits"] == 1
    assert frame.loc[("spy_legal", "PERSON_NAME"), "cross_person_share"] == 0.25, "placeholders are not counted"
    assert frame.loc[("spy_legal", "EMAIL"), "cross_person_share"] == 0.0
    assert frame.loc[("spy_medical", "PERSON_NAME"), "cross_person_share"] == 0.0, "no gold for that benchmark"
    assert frame.loc[("spy_legal", "PERSON_NAME"), "distinct_hit_share"] == 0.5, "Sam Lee is one of two distinct surrogates"
    reference = gold_variety_frame(gold).set_index(["benchmark", "label"])
    assert reference.loc[("spy_legal", "PERSON_NAME"), "distinct_ratio"] == 1.0


def test_pooled_cross_person_counts_each_distinct_surrogate_once():
    gold = {
        "spy_legal": {"PERSON_NAME": Counter({"Sam Lee": 1, "Paul Acosta": 1})},
        "spy_medical": {"PERSON_NAME": Counter({"Alex Carter": 1})},
    }
    pooled = pooled_cross_person_frame(RESULTS, gold).set_index(["scrubber", "label"])
    row = pooled.loc[("anonymizer_4b", "PERSON_NAME")]
    assert row["n"] == 6 and row["gold_hits"] == 3, "Sam Lee once on legal, Alex Carter twice on medical"
    assert row["cross_person_share"] == 0.5
    assert row["distinct_n"] == 2, "Alex Carter is one surrogate although it appears in both files"
    assert row["distinct_hits"] == 2 and row["distinct_hit_share"] == 1.0
    assert pooled.loc[("anonymizer_4b", "EMAIL"), "gold_hits"] == 0
    assert list(pooled_cross_person_frame([], gold).columns) == list(pooled.reset_index().columns)


def test_ledger_variety_frame_keeps_its_columns_when_empty():
    frame = ledger_variety_frame([_result("spy_legal", "privasis_cleaner", _radar({}, {}))])
    assert frame.empty and "scrubber" in frame.columns
