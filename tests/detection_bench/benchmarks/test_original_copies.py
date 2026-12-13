"""How much of the original PII is still in PII-RADAR's output unmodified."""

import math

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src.detection_bench.benchmarks import original_copies as oc
from src.detection_bench.benchmarks import radar_conditioning as rc
from src.detection_bench.benchmarks import replaced_spans as rs
from src.detection_bench.common.plot_utils import setup_matplotlib

setup_matplotlib()

BENCHMARK = "redact_full"
SCRUBBER = "pii_radar"


@pytest.mark.parametrize(
    ("original", "surrogate", "expected"),
    [
        # One digit inserted: fifteen of the sixteen digits repeated in one piece.
        ("4921 3456 7890 1234", "42921 3456 7890 1234", 15 / 16),
        ("Varga Éva", "Varga Antonva", 5 / 8),
        ("Varga Éva", "Pozo Graciana", 0.0),
        # A dropped digit stays dropped: no surrogate character covers two of the original's.
        ("+47 22 33 44 55", "+47 22 3- 44 55", 9 / 10),
        ("John Smith", "Smith John", 1.0),
        ("5234 7890 1234 5678", "35234 7890 1234 5678", 1.0),
        # Case, spacing and Latin diacritics do not make a copy new.
        ("Müller", "MULLER-Smith", 1.0),
        # Two characters in common are no evidence; one of a syllabic script cut from the name is.
        ("Jo Li", "Jo Smith", 0.0),
        ("刘国强", "刘", 1 / 3),
        ("山本美咲", "B本美咲", 3 / 4),
        ("", "anything", math.nan),
    ],
)
def test_verbatim_share(original, surrogate, expected):
    share = oc.verbatim_share(original, surrogate)
    assert share == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize(
    ("share", "expected"),
    [(1.0, oc.WHOLE), (0.94, oc.MOST), (0.5, oc.MOST), (0.49, oc.SOME), (0.0, oc.NONE), (math.nan, oc.NONE)],
)
def test_level(share, expected):
    assert oc.level(share) == expected


def _spans(rows):
    return pd.DataFrame(
        [
            {
                rs.BENCHMARK: BENCHMARK,
                rs.SCRUBBER: SCRUBBER,
                rs.RECORD_ID: record_id,
                rs.LABEL: label,
                rs.GOLD: gold,
                rs.SURROGATE: surrogate,
                rs.OUTCOME: "regenerated",
            }
            for record_id, label, gold, surrogate in rows
        ]
    )


def test_control_partners_come_from_another_document_of_the_same_cell():
    spans = _spans(
        [
            (0, "PHONE", "1", "a"),
            (0, "PHONE", "2", "b"),
            (1, "PHONE", "3", "c"),
            (2, "PHONE", "4", "d"),
            (0, "CITY", "5", "e"),
            (3, "EMAIL", "6", "f"),
        ]
    )
    partners = oc.control_partners(spans, seed=0)
    for row, partner in enumerate(partners[:4]):
        assert partner >= 0 and spans.at[partner, rs.LABEL] == "PHONE"
        assert spans.at[partner, rs.RECORD_ID] != spans.at[row, rs.RECORD_ID]
    assert partners[4] == -1 and partners[5] == -1, "a cell of one span has no control"
    assert (oc.control_partners(spans, seed=0) == partners).all(), "seeded"


ROWS = (
    (0, "CREDIT_CARD", "4921 3456 7890 1234", "42921 3456 7890 1234"),
    (1, "CREDIT_CARD", "5105 1000 1846 9768", "4246 3101 0001 5212"),
    (0, "PERSON_NAME", "Varga Éva", "Varga Antonva"),
    (1, "PERSON_NAME", "Kiss Péter", "Aul Antonina"),
    (2, "PERSON_NAME", "Horváth Zoltán", "Horáth Zoltán"),
)


def _results(counts):
    """Span-eval results whose `radar` counters hold `counts`: {(label, outcome): n}."""
    return [
        {
            "benchmark": BENCHMARK,
            "dataset": "redact",
            "data_type": "full",
            "scrubber": SCRUBBER,
            "span_eval": {"radar": {"outcomes": {f"{label}|{outcome}": n for (label, outcome), n in counts.items()}}},
        }
    ]


COUNTS = {
    ("CREDIT_CARD", "regenerated"): 2,
    ("CREDIT_CARD", "kept"): 2,
    ("PERSON_NAME", "regenerated"): 3,
    ("PERSON_NAME", "kept"): 1,
    ("PERSON_NAME", "removed"): 1,
    ("ORGANIZATION", "kept"): 9,
}


@pytest.fixture(scope="module")
def copies():
    return oc.build(_spans(ROWS), _results(COUNTS), kinds=("PERSON_NAME", "CREDIT_CARD"))


def test_the_kind_table_adds_up_over_every_gold_span(copies):
    table = copies.table
    assert table.index.tolist() == ["PERSON_NAME", "CREDIT_CARD", rc.ALL_KINDS], "the kinds' order, pooled last"
    assert table[oc.GOLD_SPANS].tolist() == [5, 4, 9], "ORGANIZATION is out of the kinds"
    assert np.allclose(table[list(oc.OUTCOMES)].sum(axis=1), 1.0)
    assert table.at["CREDIT_CARD", oc.KEPT] == pytest.approx(0.5)
    assert table.at["CREDIT_CARD", oc.MOST] == pytest.approx(0.5), "the card with one digit inserted"
    names = table.loc["PERSON_NAME"]
    assert (names[oc.MOST], names[oc.SOME], names[oc.ANY_COPY]) == pytest.approx((2 / 3, 0.0, 2 / 3))
    # Half or more of the original: one card of four gold cards, plus the two cards left as they were.
    assert table.at["CREDIT_CARD", oc.HALF_OR_MORE] == pytest.approx(0.25)
    assert table.at["CREDIT_CARD", oc.ORIGINAL_LEFT] == pytest.approx(0.75)
    assert table.at[rc.ALL_KINDS, oc.REPLACED_SPANS] == len(ROWS)


def test_the_control_reads_another_documents_original(copies):
    frame = copies.frame
    assert frame[oc.CONTROL].notna().all()
    assert copies.table.at["CREDIT_CARD", f"{oc.CONTROL_PREFIX}{oc.MOST}"] == 0.0, "no card repeats another's"


def test_build_refuses_spans_the_eval_did_not_count():
    with pytest.raises(ValueError, match="differ"):
        oc.build(_spans(ROWS), _results({**COUNTS, ("PERSON_NAME", "regenerated"): 4}), kinds=("PERSON_NAME",))


def test_cells_examples_and_write(copies, tmp_path):
    shown = oc.cells(copies.table)
    assert shown.loc["Card number", "Left as it was"] == "50.0"
    assert shown.loc["Name", "Replaced: half of the original or more (chance)"] == "66.7 (0.0)"
    picked = oc.examples(copies.frame, per_kind=1)
    assert sorted(picked[rs.GOLD]) == ["4921 3456 7890 1234", "Horváth Zoltán"], "the most of the original first"
    paths = oc.write(copies, tmp_path, stem="copies")
    assert {path.name for path in paths} == {
        "copies_by_kind.csv",
        "copies_outcome_counts.csv",
        "copies_bars.pdf",
        "copies_bars.png",
    }
