"""Cross-field coherence rates from the population pairs: consistency, name-to-e-mail link, phone region."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from src.detection_bench.benchmarks import coherence
from src.detection_bench.benchmarks.populations import COLUMNS, GOLD_COLUMN


def frame(rows: list[tuple[str, str, str, str, str]]) -> pd.DataFrame:
    """Rows are (sample_id, label, population, value, gold)."""
    return pd.DataFrame(rows, columns=["sample_id", "label", "population", "value", GOLD_COLUMN])


def test_consistency_counts_repeated_gold_values_per_document() -> None:
    pairs = coherence.generated_pairs(
        frame(
            [
                ("d1", "PERSON_NAME", "gen", "Alex Carter", "Ada Lovelace"),
                ("d1", "PERSON_NAME", "gen", "Alex Carter", "Ada Lovelace"),
                ("d1", "PERSON_NAME", "gen", "Sam Fox", "Alan Turing"),
                ("d1", "PERSON_NAME", "gen", "Kim Lee", "Alan Turing"),
                # The same value in another document is a separate question.
                ("d2", "PERSON_NAME", "gen", "Bo Li", "Ada Lovelace"),
                ("d2", "PERSON_NAME", "fn", "Ada Lovelace", None),
            ]
        )
    )
    stats = coherence.consistency_stats(pairs)
    assert stats == {"n_repeated": 2, coherence.CONSISTENCY: 0.5}
    assert math.isnan(coherence.consistency_stats(pairs.iloc[:0])[coherence.CONSISTENCY])


def test_name_email_link_compares_the_surrogate_side_with_the_gold_side() -> None:
    pairs = coherence.generated_pairs(
        frame(
            [
                # Linked on both sides: the surrogate address carries the surrogate name.
                ("d1", "PERSON_NAME", "gen", "Alex Carter", "Ada Lovelace"),
                ("d1", "EMAIL", "gen", "alex.carter@mail.org", "ada.lovelace@mail.org"),
                # Linked in gold, opaque in the surrogates.
                ("d2", "PERSON_NAME", "gen", "Sam Fox", "Alan Turing"),
                ("d2", "EMAIL", "gen", "user123@example.com", "aturing@mail.org"),
                # A document with only a name is not asked.
                ("d3", "PERSON_NAME", "gen", "Kim Lee", "Grace Hopper"),
            ]
        )
    )
    stats = coherence.name_email_stats(pairs)
    assert stats == {"n_name_email_docs": 2, coherence.NAME_EMAIL_LINK: 0.5, coherence.NAME_EMAIL_LINK_GOLD: 1.0}


def test_phone_region_is_judged_where_both_numbers_name_a_country() -> None:
    pairs = coherence.generated_pairs(
        frame(
            [
                ("d1", "PHONE", "gen", "+49 30 901820", "+48 12 345 67 89"),
                ("d2", "PHONE", "gen", "+48 22 123 45 67", "+48 12 345 67 89"),
                # An unparsable surrogate leaves the pair out.
                ("d3", "PHONE", "gen", "anonymized_phone_001", "+48 12 345 67 89"),
                ("d4", "EMAIL", "gen", "x@y.org", "a@b.org"),
            ]
        )
    )
    stats = coherence.phone_region_stats(pairs)
    assert stats == {"n_phone_pairs": 2, coherence.PHONE_REGION_KEPT: 0.5}


def test_coherence_stats_join_the_three_rates() -> None:
    stats = coherence.coherence_stats(frame([("d1", "PERSON_NAME", "gen", "Alex Carter", "Ada Lovelace")]))
    assert list(stats) == list(coherence.COHERENCE_COLUMNS)
    assert stats["n_repeated"] == 0 and math.isnan(stats[coherence.PHONE_REGION_KEPT])


def test_coherence_frame_keeps_rewriter_files_only(tmp_path: Path) -> None:
    def write(scrubber: str, gold: str | None, outcome: str) -> None:
        pd.DataFrame(
            [("toy", scrubber, "d1", "PERSON_NAME", "name", "Alex Carter", outcome, 0.9, gold)], columns=list(COLUMNS)
        ).to_parquet(tmp_path / f"toy.{scrubber}.parquet", index=False)

    write("radar", "Ada Lovelace", "regenerated")
    write("presidio", None, "full")
    frame = coherence.coherence_frame(sorted(tmp_path.glob("*.parquet")), fancy_names={"radar": "PII-RADAR", "presidio": "P"})
    assert frame.scrubber.tolist() == ["PII-RADAR"] and frame.n_repeated.tolist() == [0]
