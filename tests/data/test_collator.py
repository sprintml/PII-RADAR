"""Batch collation for plain and profile-conditioned ReGen rows (`data.collator`)."""

import pytest

from src.edit_regen.data.collator import (
    ProfileConditionedRegenDataCollator,
    RegenTextDocumentDataCollator,
)
from tests.support.tokenizers import word_level_tokenizer


def test_regen_collator_uses_only_standard_batch_keys(ab_tokenizer):
    collator = RegenTextDocumentDataCollator(tokenizer=ab_tokenizer, mlm=False)
    batch = collator(
        [
            {"input_ids": [2, 3], "labels": [9, 3], "user_id": "u"},
            {"input_ids": [2], "labels": [9], "user_id": "v"},
        ]
    )
    assert set(batch) == {"input_ids", "attention_mask", "labels", "other_fields"}
    assert not any(key.startswith("batch_") for key in batch)
    assert batch["input_ids"].shape == batch["labels"].shape
    assert batch["labels"][1, 1].item() == -100


def _replacement_rows():
    return [
        {
            "input_ids": [2, 3, 2],
            "labels": [9, 3, 9],
            "pii_positions": {"name": [1]},
            "target_input_ids": [2, 3, 3, 3, 2],
            "edit_spans": [
                {
                    "source_start": 1,
                    "source_end": 2,
                    "target_ids": [3, 3, 3],
                    "pii_type": "name",
                }
            ],
        },
        {
            "input_ids": [3],
            "labels": [9],
            "pii_positions": {},
            "target_input_ids": [3],
            "edit_spans": [],
        },
    ]


def test_conditioned_collator_keeps_ragged_spans_as_a_model_input(ab_tokenizer):
    collator = ProfileConditionedRegenDataCollator(tokenizer=ab_tokenizer, mlm=False)
    rows = _replacement_rows()
    batch = collator(rows)

    # edit_spans is a *model* input: the forward decodes them from the
    # upsampled span positions, so it must not be swept into other_fields.
    assert batch["edit_spans"] == [rows[0]["edit_spans"], []]
    assert batch["input_ids"].shape == batch["labels"].shape == (2, 3)
    assert batch["labels"][1].tolist() == [9, -100, -100]
    assert batch["other_fields"]["target_input_ids"] == [
        rows[0]["target_input_ids"],
        rows[1]["target_input_ids"],
    ]


def test_conditioned_collator_omits_spans_for_detection_benchmarks(ab_tokenizer):
    collator = ProfileConditionedRegenDataCollator(tokenizer=ab_tokenizer, mlm=False)
    batch = collator([{"input_ids": [2, 3], "labels": [9, 3]}])
    assert "edit_spans" not in batch
    rows = _replacement_rows()
    del rows[1]["edit_spans"]
    with pytest.raises(ValueError, match="every feature carries edit_spans"):
        collator(rows)


def test_conditioned_collator_keeps_the_text_profile_row_intact():
    """A text-conditioned row: the profile is already in input_ids, its labels
    are -100, and the collator pads the row as one sequence with no encoder keys."""
    tokenizer = word_level_tokenizer("a", "b", padding_side="left")
    collator = ProfileConditionedRegenDataCollator(tokenizer=tokenizer, mlm=False)
    rows = [
        {"input_ids": [2, 3, 1, 2, 3, 1], "labels": [-100, -100, -100, 9, 3, 9],
         "profile_length": 3, "pii_positions": {"name": [1]},
         "edit_spans": [{"source_start": 1, "source_end": 2, "target_ids": [3, 3],
                         "pii_type": "name"}]},
        {"input_ids": [3, 1, 2, 1], "labels": [-100, -100, 9, 9], "profile_length": 2,
         "pii_positions": {}, "edit_spans": []},
    ]
    batch = collator(rows)
    assert batch["input_ids"].tolist() == [[2, 3, 1, 2, 3, 1], [0, 0, 3, 1, 2, 1]]
    assert batch["labels"].tolist() == [[-100, -100, -100, 9, 3, 9], [-100, -100, -100, -100, 9, 9]]
    assert batch["attention_mask"].tolist() == [[1] * 6, [0, 0, 1, 1, 1, 1]]
    assert batch["edit_spans"] == [rows[0]["edit_spans"], []]
    assert not any(key.startswith("encoder_") for key in batch)
    assert batch["other_fields"]["profile_length"] == [3, 2]
