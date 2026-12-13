"""Per-kind gold coverage (`src.detection_bench.benchmarks.mask_coverage_kinds`) against the pooled mask-coverage counts."""

import json

import pandas as pd
import pytest

from src.detection_bench.benchmarks import mask_coverage as mc
from src.detection_bench.benchmarks import mask_coverage_kinds as mk
from src.detection_bench.benchmarks import selection as s
from src.detection_bench.benchmarks.generic_tokens import (
    COUNT_GENERIC_WORDS,
    GENERIC_WORDS_ENV,
    IGNORE_GENERIC_WORDS,
)

TEXT = "Mail John Smith at john@ex.org now"
NAME = (5, 15, "PERSON_NAME")
EMAIL = (19, 30, "EMAIL")
BENCHMARK = "privasis_zero_hard"


def doc(text=TEXT, spans=(NAME, EMAIL), **extra):
    return dict(text=text, scrubbed_text=text, language="en",
                spans=[{"start": a, "end": b, "label": label, "value": text[a:b]} for a, b, label in spans], **extra)


def gate(*intervals):
    return s.Selection(tuple(intervals), "gate", True)


def stat(counts, label, level, name):
    return counts[mk.join_key(label, level, name)]


@pytest.mark.parametrize("policy", [COUNT_GENERIC_WORDS, IGNORE_GENERIC_WORDS])
@pytest.mark.parametrize("intervals", [(), ((5, 9),), ((5, 15),), ((5, 15), (19, 23)), ((0, len(TEXT)),)])
def test_kind_counts_sum_to_the_pooled_counts(monkeypatch, intervals, policy):
    monkeypatch.setenv(GENERIC_WORDS_ENV, policy)
    record = doc()
    kinds = mk.record_kind_counts(record, BENCHMARK, None, gate(*intervals))
    pooled = mc.record_counts(record, BENCHMARK, None, gate(*intervals))
    for level in mk.LEVELS:
        for name, key in ((mk.GOLD, f"gold_{level}"), (mk.FULL, f"{level}_full"), (mk.OVERLAP, f"{level}_overlap")):
            total = sum(stat(kinds, label, level, name) for label in ("PERSON_NAME", "EMAIL"))
            assert total == pooled[key], (level, name)


# A street-type word inside a gold address: gold under `count`, left out under `ignore`.
ADDRESS_TEXT = "Mail John Smith at 12 Oak Street now"
ADDRESS = (19, 32, "ADDRESS")


@pytest.mark.parametrize("policy,gold_tokens", [(COUNT_GENERIC_WORDS, 2 + 3), (IGNORE_GENERIC_WORDS, 2 + 2)])
@pytest.mark.parametrize("intervals", [(), ((5, 15), (19, 21), (22, 25)), ((0, len(ADDRESS_TEXT)),)])
def test_kind_counts_follow_the_pooled_counts_under_each_generic_word_policy(monkeypatch, intervals, policy,
                                                                            gold_tokens):
    monkeypatch.setenv(GENERIC_WORDS_ENV, policy)
    record = doc(ADDRESS_TEXT, (NAME, ADDRESS))
    # Nemotron keeps ADDRESS gold (Privasis retires it).
    kinds = mk.record_kind_counts(record, "nemotron_test", None, gate(*intervals))
    pooled = mc.record_counts(record, "nemotron_test", None, gate(*intervals))
    assert pooled["gold_token"] == gold_tokens
    for level in mk.LEVELS:
        for name, key in ((mk.GOLD, f"gold_{level}"), (mk.FULL, f"{level}_full"), (mk.OVERLAP, f"{level}_overlap")):
            total = sum(stat(kinds, label, level, name) for label in ("PERSON_NAME", "ADDRESS"))
            assert total == pooled[key], (level, name)


def test_partial_selection_is_overlap_but_not_full():
    counts = mk.record_kind_counts(doc(), BENCHMARK, None, gate((5, 9)))
    assert stat(counts, "PERSON_NAME", mk.SPAN, mk.GOLD) == 1
    assert stat(counts, "PERSON_NAME", mk.SPAN, mk.FULL) == 0
    assert stat(counts, "PERSON_NAME", mk.SPAN, mk.OVERLAP) == 1
    assert stat(counts, "PERSON_NAME", mk.TOKEN, mk.GOLD) == 2
    assert stat(counts, "PERSON_NAME", mk.TOKEN, mk.FULL) == 1
    assert stat(counts, "EMAIL", mk.SPAN, mk.OVERLAP) == 0


def test_an_interval_with_two_labels_counts_under_each():
    record = doc(spans=(NAME, (5, 15, "USERNAME")))
    counts = mk.record_kind_counts(record, BENCHMARK, None, gate((5, 15)))
    assert stat(counts, "PERSON_NAME", mk.SPAN, mk.FULL) == stat(counts, "USERNAME", mk.SPAN, mk.FULL) == 1
    assert mc.record_counts(record, BENCHMARK, None, gate((5, 15)))["gold_span"] == 1


def test_a_kind_outside_the_scope_is_neither_reported_nor_gold():
    counts = mk.record_kind_counts(doc(), BENCHMARK, {"EMAIL"}, gate((5, 15), (19, 30)))
    assert not any(key.startswith("PERSON_NAME") for key in counts)
    assert stat(counts, "EMAIL", mk.SPAN, mk.FULL) == 1


def test_evaluate_file_scores_the_gate_per_track_and_caches(tmp_path):
    folder = tmp_path / BENCHMARK
    folder.mkdir()
    path = folder / "documents.radar.jsonl"
    # The first record's gate edits the name at 0.9; the second carries no gate, so its evidence is unavailable.
    records = [doc(radar_copy_probabilities=[[5, 9, 0.1], [10, 15, 0.2]]), doc()]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    cache = tmp_path / "cache"
    result = mk.evaluate_file(path, copy_threshold=0.9, cache_dir=cache)
    assert result["records"] == {mk.VERIFIED: 1, mk.UNAVAILABLE: 1}
    frame = mk.kind_frame([result])
    name = frame[(frame.label == "PERSON_NAME") & (frame.level == mk.SPAN)].iloc[0]
    assert (name[mk.GOLD], name[mk.FULL], name[mk.STRICT_RECALL]) == (1, 1, 1.0)
    email = frame[(frame.label == "EMAIL") & (frame.level == mk.SPAN)].iloc[0]
    assert email[mk.STRICT_RECALL] == 0.0
    assert mk.evaluate_file(path, copy_threshold=0.9, cache_dir=cache) == result
    # A copy threshold below every stored probability edits nothing; it is cached under its own key.
    lower = mk.evaluate_file(path, copy_threshold=0.05, cache_dir=cache)
    assert sum(stat(lower["counts"][mk.VERIFIED], "PERSON_NAME", level, mk.FULL) for level in mk.LEVELS) == 0
    assert len(list(cache.glob("*.json"))) == 2


def _frame(rows):
    return mk.with_recall(pd.DataFrame(rows, columns=["benchmark", "scrubber", "label", "level", *mk.STATS]))


def test_pooled_frame_sums_counts_and_refuses_uneven_coverage():
    frame = _frame([
        ("a", "x", "EMAIL", mk.SPAN, 10, 5, 6), ("b", "x", "EMAIL", mk.SPAN, 30, 25, 27),
        ("a", "y", "EMAIL", mk.SPAN, 10, 10, 10), ("b", "y", "EMAIL", mk.SPAN, 30, 15, 20),
    ])
    pooled = mk.pooled_frame(frame).set_index("scrubber")
    assert pooled.at["x", mk.STRICT_RECALL] == pytest.approx(30 / 40)
    assert pooled.at["y", mk.RELAXED_RECALL] == pytest.approx(30 / 40)
    with pytest.raises(ValueError, match="different benchmarks"):
        mk.pooled_frame(frame.iloc[:3])


def test_recall_table_orders_by_gold_and_drops_rare_kinds():
    pooled = mk.with_recall(pd.DataFrame(
        [("x", "EMAIL", mk.SPAN, 600, 300, 400), ("y", "EMAIL", mk.SPAN, 600, 540, 560),
         ("x", "PERSON_NAME", mk.SPAN, 900, 450, 900), ("y", "PERSON_NAME", mk.SPAN, 900, 900, 900),
         ("x", "IBAN", mk.SPAN, 9, 1, 2), ("y", "IBAN", mk.SPAN, 9, 5, 6)],
        columns=["scrubber", "label", "level", *mk.STATS],
    ))
    table = mk.recall_table(pooled, ["y", "x"], min_gold=500)
    assert list(table.index) == ["PERSON_NAME", "EMAIL"]
    assert list(table.columns) == [mk.GOLD, "y", "x"]
    assert table.at["EMAIL", "y"] == pytest.approx(0.9)
    delta = mk.delta_table(table, "y")
    assert list(delta.columns) == [mk.GOLD, "x"] and delta.at["PERSON_NAME", "x"] == pytest.approx(-0.5)


def test_latex_table_covers_every_kind_and_system():
    table = pd.DataFrame({mk.GOLD: [1200, 700], "x": [0.5, 0.8], "y": [0.9, 0.7]}, index=["PERSON_NAME", "OTHER_EVENT"])
    names = {"x": "System X", "y": "System Y"}
    tex = mk.latex_recall_table({mk.SPAN: table}, ["x", "y"], names=names, caption="c", label="tab:x")
    assert "Other event" in tex and r"\textbf{0.900}" in tex and "1,200" in tex


@pytest.mark.parametrize("label,expected", [
    ("GENERIC_ID", "Generic ID"), ("HTTP_COOKIE", "HTTP cookie"), ("API_KEY", "API key"), ("URL", "URL"),
    ("COMPENSATION_AND_SALARY", "Compensation and salary"), ("EMAIL", "E-mail"),
])
def test_kind_display_name_spells_acronyms_and_prefers_the_given_names(label, expected):
    assert mk.kind_display_name(label, {"EMAIL": "E-mail"}) == expected
