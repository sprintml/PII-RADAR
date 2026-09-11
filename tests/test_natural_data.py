"""Alignment contract for variable-length natural-document replacement pairs.

These pin the properties the 500k data audit certifies: occurrences are
recorded rather than searched for, source and target token lengths are
unconstrained, and every replacement splices back to the exact target
document.
"""

import pytest

from src.edit_regen.data.natural import (
    Replacement,
    align_token_edits,
    ctc_minimum_length,
    render_replacements,
    required_upsample_factor,
    tokenize_pair,
)


def test_repeated_values_record_occurrences_not_search():
    source, target, spans = render_replacements(
        "Amy met Amy.",
        [
            Replacement(0, 3, "name", "Li", "Christopher"),
            Replacement(8, 11, "name", "Li", "Christopher"),
        ],
    )
    assert source == "Li met Li."
    assert target == "Christopher met Christopher."
    assert [(s["source_start"], s["source_end"]) for s in spans] == [(0, 2), (7, 9)]


def test_ctc_repeated_target_tokens_need_extra_slots():
    assert ctc_minimum_length([2, 2, 3, 3, 3]) == 8


def test_required_upsample_factor_is_the_ceiling_of_ctc_length_over_span():
    edit = {"source_start": 3, "source_end": 5, "target_ids": [2, 2, 3, 3, 3]}
    assert required_upsample_factor(edit) == 4
    assert required_upsample_factor({**edit, "source_end": 13}) == 1
    assert required_upsample_factor({**edit, "target_ids": [7, 8, 9]}) == 2
    with pytest.raises(ValueError, match="at least one source token"):
        required_upsample_factor({**edit, "source_end": 3})


def test_boundary_merge_keeps_exact_replacement_tokens():
    # The source's first token owns its leading space and replacement, while
    # the target merges a trailing punctuation mark differently. Adjacent copy
    # anchors expand the span rather than dropping the row.
    edits, positions = align_token_edits(
        [1, 2, 3, 4],
        [(0, 1), (1, 3), (3, 4), (4, 5)],
        [1, 5, 6, 4],
        [(0, 1), (1, 5), (5, 7), (7, 8)],
        [
            dict(
                source_start=2,
                source_end=3,
                target_start=2,
                target_end=6,
                pii_type="name",
            )
        ],
    )
    assert edits == [
        dict(source_start=1, source_end=3, target_ids=[5, 6], pii_type="name")
    ]
    assert positions == {"name": [1, 2]}


def test_same_value_pii_remains_edit_supervision():
    edits, _ = align_token_edits(
        [1, 2, 3],
        [(0, 1), (1, 2), (2, 3)],
        [1, 2, 3],
        [(0, 1), (1, 2), (2, 3)],
        [
            dict(
                source_start=1,
                source_end=2,
                target_start=1,
                target_end=2,
                pii_type="name",
            )
        ],
    )
    assert edits[0]["target_ids"] == [2]


def test_overlapping_replacements_rejected():
    with pytest.raises(ValueError, match="overlap"):
        render_replacements(
            "test",
            [
                Replacement(0, 3, "a", "A", "B"),
                Replacement(2, 4, "b", "C", "D"),
            ],
        )


def test_source_target_lengths_unconstrained_with_real_qwen():
    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
    from src.edit_regen.models.regen import RegenTokenizer

    tokenizer = RegenTokenizer.from_pretrained(
        QWEN_REPOSITORY, revision=QWEN_REVISION, local_files_only=True
    )
    pairs = [
        ("Li", "María-José Fernández"),
        ("2255", "1111111111111111111111111111111111"),
        ("A@example.org", "long.dotted.account@subdomain.example.co.uk"),
    ]
    for source_value, target_value in pairs:
        source, target, spans = render_replacements(
            "Please contact OLD; OLD is waiting.",
            [
                Replacement(15, 18, "name", source_value, target_value),
                Replacement(20, 23, "name", source_value, target_value),
            ],
        )
        row = tokenize_pair(source, target, spans, tokenizer)

        spliced, cursor = [], 0
        for edit in row["edit_spans"]:
            spliced.extend(row["input_ids"][cursor : edit["source_start"]])
            spliced.extend(edit["target_ids"])
            cursor = edit["source_end"]
        spliced.extend(row["input_ids"][cursor:])

        assert spliced == row["target_input_ids"]
        assert all(
            row["labels"][position] != tokenizer.copy_token_id
            for edit in row["edit_spans"]
            for position in range(edit["source_start"], edit["source_end"])
        )
