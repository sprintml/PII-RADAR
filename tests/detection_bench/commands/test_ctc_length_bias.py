import pandas as pd
import pytest

from src.detection_bench.commands.ctc_length_bias import (
    ALL_SPANS,
    EQUAL,
    FITTING_SPANS,
    LONGER,
    OUTCOME_HEADER,
    SHORTER,
    SPANS_HEADER,
    TARGET_LONGER,
    VALID_SPANS,
    batches,
    length_outcome,
    span_outcome,
    summary_table,
)


@pytest.mark.parametrize(("output", "target", "expected"), [(2, 3, SHORTER), (3, 3, EQUAL), (4, 3, LONGER)])
def test_length_outcome_compares_output_with_target(output: int, target: int, expected: str) -> None:
    assert length_outcome(output_tokens=output, target_tokens=target) == expected


def test_span_outcome_counts_exact_text_as_equal_length() -> None:
    same_text = {"output_text": "a b", "target_text": "a b", "output_tokens": 2, "target_tokens": 3}
    assert span_outcome(same_text) == EQUAL
    assert span_outcome(same_text | {"output_text": "a"}) == SHORTER


def test_summary_table_splits_by_longer_target_fitting_frames_and_valid_target() -> None:
    spans = pd.DataFrame(
        {
            "source_tokens": [2, 2, 5, 5],
            "target_tokens": [4, 4, 3, 3],
            "target_frames": [4, 7, 3, 3],
            "frames_per_token": [3, 3, 3, 3],
            "outcome": [SHORTER, EQUAL, EQUAL, LONGER],
            "valid_target": [True, False, True, False],
        }
    )
    table = summary_table(spans)
    assert table.loc[ALL_SPANS, SPANS_HEADER] == 4
    assert table.loc[ALL_SPANS + TARGET_LONGER, OUTCOME_HEADER[SHORTER]] == 50
    assert table.loc[VALID_SPANS, OUTCOME_HEADER[EQUAL]] == 50
    assert table.loc[VALID_SPANS + TARGET_LONGER, SPANS_HEADER] == 1
    # The second span needs 7 frames but its 2 source tokens give 6.
    assert table.loc[FITTING_SPANS + TARGET_LONGER, SPANS_HEADER] == 1
    assert table.loc[FITTING_SPANS + TARGET_LONGER, OUTCOME_HEADER[SHORTER]] == 100


def test_batches_keep_padded_size_under_budget() -> None:
    rows = [{"input_ids": [0] * length} for length in (5, 1, 3, 4)]
    grouped = list(batches(rows, batch_tokens=8))
    assert all(len(batch) * len(batch[-1]["input_ids"]) <= 8 for batch in grouped)
    assert sum(len(batch) for batch in grouped) == len(rows)
