"""The scorecard joins validity, variety, near-copy and coherence per (benchmark, scrubber)."""

from __future__ import annotations

import math

import pandas as pd

from src.detection_bench.benchmarks import scorecard
from src.detection_bench.benchmarks.coherence import COHERENCE_COLUMNS


def test_scorecard_averages_kinds_pools_near_copies_and_joins_coherence() -> None:
    validity_df = pd.DataFrame(
        [
            {
                "benchmark": "b",
                "scrubber": "PII-RADAR",
                "label": "PHONE",
                "n": 100,
                "valid_rate": 1.0,
            },
            {
                "benchmark": "b",
                "scrubber": "PII-RADAR",
                "label": "EMAIL",
                "n": 100,
                "valid_rate": 0.5,
            },
            # Under the support floor: ignored.
            {
                "benchmark": "b",
                "scrubber": "PII-RADAR",
                "label": "IPV4",
                "n": 3,
                "valid_rate": 0.0,
            },
        ]
    )
    variety_df = pd.DataFrame(
        [
            {
                "benchmark": "b",
                "scrubber": "PII-RADAR",
                "label": "PHONE",
                "n": 100,
                "distinct_ratio": 1.0,
                "top10_share": 0.2,
            },
            {
                "benchmark": "b",
                "scrubber": "PII-RADAR",
                "label": "EMAIL",
                "n": 100,
                "distinct_ratio": 0.5,
                "top10_share": 0.4,
            },
        ]
    )
    pair_counts = pd.DataFrame(
        {"regenerated": [100, 300], "near_copy": [10, 70]},
        index=pd.MultiIndex.from_tuples(
            [("b", "PII-RADAR", "PHONE"), ("b", "PII-RADAR", "EMAIL")],
            names=["benchmark", "scrubber", "label"],
        ),
    )
    coherence_df = pd.DataFrame(
        [
            {
                "benchmark": "b",
                "scrubber": "PII-RADAR",
                **dict(zip(COHERENCE_COLUMNS, [4, 0.75, 2, 0.5, 1.0, 3, 1 / 3])),
            }
        ]
    )
    card = scorecard.scorecard(
        validity_df=validity_df,
        variety_df=variety_df,
        pair_counts=pair_counts,
        coherence_df=coherence_df,
    )
    row = card.loc[("b", "PII-RADAR")]
    assert list(card.columns) == list(scorecard.SCORECARD_COLUMNS)
    assert "regex_auc" not in card.columns, "the ladder is reported on its own"
    assert row[scorecard.VALID_RATE] == 0.75, "the three-span kind is not averaged in"
    assert row[scorecard.DISTINCT_RATIO] == 0.75 and math.isclose(
        row[scorecard.TOP10_SHARE], 0.3
    )
    assert (
        row[scorecard.NEAR_COPY_SHARE] == 80 / 400
    ), "pooled over spans, not averaged over kinds"
    assert (
        row[scorecard.CONSISTENCY] == 0.75 and row[scorecard.PHONE_REGION_KEPT] == 1 / 3
    )
    assert "n_repeated" not in card.columns


def test_cells_bold_the_best_direction_per_column_and_print_averages() -> None:
    card = pd.DataFrame(
        {
            scorecard.TOP10_SHARE: [0.9, 0.5, 0.5],
            scorecard.VALID_RATE: [1.0, 0.2, float("nan")],
            scorecard.NAME_EMAIL_LINK_GOLD: [0.3, 0.0, 0.1],
        },
        index=pd.MultiIndex.from_tuples(
            [("b1", "A"), ("b1", "B"), ("b2", "A")], names=["benchmark", "scrubber"]
        ),
    )
    cells = scorecard.scorecard_cells(card.loc["b1"])
    assert cells[scorecard.HEADERS[scorecard.TOP10_SHARE]].tolist() == [
        "0.900",
        r"\textbf{0.500}",
    ], "lower top-10 share wins"
    assert cells[scorecard.HEADERS[scorecard.VALID_RATE]].tolist() == [
        r"\textbf{1.000}",
        "0.200",
    ]
    assert cells[scorecard.HEADERS[scorecard.NAME_EMAIL_LINK_GOLD]].tolist() == [
        "0.300",
        "0.000",
    ], "unranked"
    average = scorecard.average_scorecard(card)
    assert (
        average.loc["A", scorecard.TOP10_SHARE] == 0.7
        and average.loc["A", scorecard.VALID_RATE] == 1.0
    )
    tables = scorecard.scorecard_tables(
        card, benchmark_name=str.upper, scrubber_order=("B", "A")
    )
    assert [heading for heading, _ in tables] == [
        "surrogate-quality / b1",
        "surrogate-quality / b2",
        "surrogate-quality / average",
    ]
    assert "B1" in tables[0][1] and tables[0][1].index("B &") < tables[0][1].index(
        "A &"
    ), "scrubber order kept"
