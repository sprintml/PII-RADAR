import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data.collator import (
    ProfileConditionedRegenDataCollator,
    ProfileTextDocumentDataCollator,
    RegenTextDocumentDataCollator,
    SampledCanvasProfileTextDocumentDataCollator,
    _pad_aligned_sequences,
)
from src.edit_regen.models.losses import label_masks


def _tokenizer():
    backend = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3}))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )


def test_regen_collator_uses_only_standard_batch_keys():
    collator = RegenTextDocumentDataCollator(tokenizer=_tokenizer(), mlm=False)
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


def test_label_masks_separate_copy_and_edit():
    labels = torch.tensor([[10, 2, -100]])
    copy_mask, edit_mask = label_masks(labels, None, vocab_size=4, copy_token_id=10)
    assert copy_mask.tolist() == [[True, False, False]]
    assert edit_mask.tolist() == [[False, True, False]]


def test_profile_collator_pads_aligned_annotations():
    tokenizer = _tokenizer()
    tokenizer.padding_side = "left"
    collator = ProfileTextDocumentDataCollator(tokenizer=tokenizer, mlm=False)
    batch = collator(
        [
            {
                "input_ids": [2, 3],
                "profile_token_roles": [1, 2],
                "profile_field_ids": [0, 0],
                "source_id": "u",
            },
            {
                "input_ids": [2],
                "profile_token_roles": [2],
                "profile_field_ids": [1],
                "source_id": "v",
            },
        ]
    )

    assert batch["profile_token_roles"].tolist() == [[1, 2], [0, 2]]
    assert batch["profile_field_ids"].tolist() == [[0, 0], [-1, 1]]
    assert batch["other_fields"] == {"source_id": ["u", "v"]}
    torch.testing.assert_close(batch["encoder_input_ids"], batch["input_ids"])
    torch.testing.assert_close(
        batch["encoder_attention_mask"], batch["attention_mask"]
    )


def test_profile_collator_pads_native_encoder_inputs_independently():
    qwen = _tokenizer()
    qwen.padding_side = "left"
    encoder = _tokenizer()
    encoder.padding_side = "right"
    collator = ProfileTextDocumentDataCollator(
        tokenizer=qwen,
        encoder_tokenizer=encoder,
        mlm=False,
    )
    batch = collator(
        [
            {
                "input_ids": [2, 3],
                "profile_token_roles": [1, 2],
                "profile_field_ids": [0, 0],
                "encoder_input_ids": [2, 3, 2],
                "encoder_attention_mask": [1, 1, 1],
            },
            {
                "input_ids": [3],
                "profile_token_roles": [2],
                "profile_field_ids": [1],
                "encoder_input_ids": [3, 2],
                "encoder_attention_mask": [1, 1],
            },
        ]
    )

    assert batch["input_ids"].tolist() == [[2, 3], [0, 3]]
    assert batch["encoder_input_ids"].tolist() == [[2, 3, 2], [3, 2, 0]]
    assert batch["encoder_attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]


def test_profile_collator_rejects_misaligned_annotations():
    collator = ProfileTextDocumentDataCollator(tokenizer=_tokenizer(), mlm=False)
    with pytest.raises(ValueError, match="same length"):
        collator(
            [
                {
                    "input_ids": [2, 3],
                    "profile_token_roles": [1],
                    "profile_field_ids": [0, 0],
                }
            ]
        )


def test_sampled_canvas_profile_collator_uses_rounded_enlarged_canvas(monkeypatch):
    qwen = _tokenizer()
    qwen.padding_side = "left"
    encoder = _tokenizer()
    encoder.padding_side = "right"
    collator = SampledCanvasProfileTextDocumentDataCollator(
        tokenizer=qwen,
        encoder_tokenizer=encoder,
        mlm=False,
        canvas_max_length=64,
        canvas_padding_multiple=8,
        full_canvas_probability=0.15,
    )
    draws = iter((0.5, 0.5))
    monkeypatch.setattr(collator, "_random", lambda: next(draws))
    long_ids = [2] * 23
    batch = collator(
        [
            {
                "input_ids": long_ids,
                "profile_token_roles": [1] * 23,
                "profile_field_ids": [0] * 23,
                "encoder_input_ids": [2, 3],
            },
            {
                "input_ids": [3],
                "profile_token_roles": [2],
                "profile_field_ids": [1],
                "encoder_input_ids": [3],
            },
        ]
    )

    assert batch["input_ids"].shape == (2, 32)
    assert batch["attention_mask"].tolist() == [[1] * 32, [1] * 32]
    assert batch["labels"][1].tolist() == [3] + [0] * 31
    assert batch["profile_token_roles"][1].tolist() == [2] + [0] * 31
    assert batch["profile_field_ids"][1].tolist() == [1] + [-1] * 31
    assert batch["encoder_input_ids"].tolist() == [[2, 3], [3, 0]]
    assert batch["encoder_attention_mask"].tolist() == [[1, 1], [1, 0]]


def test_sampled_canvas_profile_collator_supervises_eos_and_pad(monkeypatch):
    backend = Tokenizer(
        WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3, "[EOS]": 4})
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    collator = SampledCanvasProfileTextDocumentDataCollator(
        tokenizer=tokenizer,
        mlm=False,
        canvas_max_length=8,
        canvas_padding_multiple=8,
        full_canvas_probability=0.15,
    )
    monkeypatch.setattr(collator, "_random", lambda: 0.1)
    batch = collator(
        [
            {
                "input_ids": [2, 3, 4],
                "profile_token_roles": [1, 2, 0],
                "profile_field_ids": [0, 0, -1],
            }
        ]
    )

    assert batch["input_ids"][0].tolist() == [2, 3, 4, 0, 0, 0, 0, 0]
    assert batch["labels"][0].tolist() == [2, 3, 4, 0, 0, 0, 0, 0]
    assert not batch["labels"].eq(-100).any()


def test_sampled_canvas_profile_collator_requires_terminal_eos():
    backend = Tokenizer(
        WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3, "[EOS]": 4})
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    collator = SampledCanvasProfileTextDocumentDataCollator(
        tokenizer=tokenizer,
        mlm=False,
        canvas_max_length=8,
    )
    with pytest.raises(ValueError, match="terminal EOS"):
        collator(
            [
                {
                    "input_ids": [2, 3],
                    "profile_token_roles": [1, 2],
                    "profile_field_ids": [0, 0],
                }
            ]
        )


def test_sampled_canvas_profile_collator_sometimes_uses_full_canvas(monkeypatch):
    collator = SampledCanvasProfileTextDocumentDataCollator(
        tokenizer=_tokenizer(),
        mlm=False,
        canvas_max_length=48,
        canvas_padding_multiple=16,
        full_canvas_probability=0.2,
    )
    monkeypatch.setattr(collator, "_random", lambda: 0.1)
    batch = collator(
        [
            {
                "input_ids": [2, 3],
                "profile_token_roles": [1, 2],
                "profile_field_ids": [0, 0],
            }
        ]
    )

    assert batch["input_ids"].shape == (1, 48)
    assert batch["encoder_input_ids"].shape == (1, 2)
    assert batch["attention_mask"].sum().item() == 48


def _replacement_rows():
    return [
        {
            "input_ids": [2, 3, 2],
            "labels": [9, 3, 9],
            "encoder_input_ids": [2, 3, 3],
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
            "encoder_input_ids": [2],
            "pii_positions": {},
            "target_input_ids": [3],
            "edit_spans": [],
        },
    ]


def test_conditioned_collator_keeps_ragged_spans_as_a_model_input():
    collator = ProfileConditionedRegenDataCollator(
        tokenizer=_tokenizer(), encoder_tokenizer=_tokenizer(), mlm=False
    )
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


def test_conditioned_collator_matches_independent_padding():
    """Pin the tensors against a direct pad, so the native chain cannot drift."""
    tokenizer = _tokenizer()
    collator = ProfileConditionedRegenDataCollator(
        tokenizer=tokenizer, encoder_tokenizer=tokenizer, mlm=False
    )
    rows = _replacement_rows()
    batch = collator(rows)

    ids, mask = _pad_aligned_sequences(
        [row["input_ids"] for row in rows],
        pad_token_id=tokenizer.pad_token_id,
        padding_side=tokenizer.padding_side,
    )
    labels, _ = _pad_aligned_sequences(
        [row["labels"] for row in rows],
        pad_token_id=-100,
        padding_side=tokenizer.padding_side,
    )
    encoder, encoder_mask = _pad_aligned_sequences(
        [row["encoder_input_ids"] for row in rows],
        pad_token_id=tokenizer.pad_token_id,
        padding_side=tokenizer.padding_side,
    )
    assert torch.equal(batch["input_ids"], ids)
    assert torch.equal(batch["attention_mask"], mask)
    assert torch.equal(batch["labels"], labels)
    assert torch.equal(batch["encoder_input_ids"], encoder)
    assert torch.equal(batch["encoder_attention_mask"], encoder_mask)


def test_conditioned_collator_omits_spans_for_detection_benchmarks():
    collator = ProfileConditionedRegenDataCollator(
        tokenizer=_tokenizer(), encoder_tokenizer=_tokenizer(), mlm=False
    )
    batch = collator([{"input_ids": [2, 3], "labels": [9, 3], "encoder_input_ids": [2, 3]}])
    assert "edit_spans" not in batch
    rows = _replacement_rows()
    del rows[1]["edit_spans"]
    with pytest.raises(ValueError, match="every feature carries edit_spans"):
        collator(rows)


def test_conditioned_collator_without_an_encoder_tokenizer_carries_no_profile():
    """A non-conditioned ReGen: the cached encoder column is dropped, never
    padded, and the batch is the story, its labels and the ragged spans."""
    tokenizer = _tokenizer()
    naive = ProfileConditionedRegenDataCollator(tokenizer=tokenizer, mlm=False)
    conditioned = ProfileConditionedRegenDataCollator(
        tokenizer=tokenizer, encoder_tokenizer=tokenizer, mlm=False
    )
    rows = _replacement_rows()
    batch = naive(rows)
    reference = conditioned(rows)

    assert not any(key.startswith("encoder_") for key in batch)
    assert "encoder_input_ids" not in batch["other_fields"]
    assert batch["edit_spans"] == reference["edit_spans"]
    for key in ("input_ids", "attention_mask", "labels"):
        assert torch.equal(batch[key], reference[key])
    assert batch["other_fields"] == reference["other_fields"]
    # Rows without the column collate the same way; with an encoder tokenizer
    # the column stays mandatory.
    stripped = [{k: v for k, v in row.items() if k != "encoder_input_ids"} for row in rows]
    assert torch.equal(naive(stripped)["input_ids"], batch["input_ids"])
    with pytest.raises(ValueError, match="missing encoder_input_ids"):
        conditioned(stripped)


def test_conditioned_collator_keeps_the_text_profile_row_intact():
    """A text-conditioned row: the profile is already in input_ids, its labels
    are -100, and the collator pads the row as one sequence with no encoder keys."""
    tokenizer = _tokenizer()
    tokenizer.padding_side = "left"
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
