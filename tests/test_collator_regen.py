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
    ReplacementRegenDataCollator,
    SampledCanvasProfileTextDocumentDataCollator,
    _pad_aligned_sequences,
)
from src.edit_regen.models.losses import (
    field_balanced_replacement_loss,
    label_masks,
)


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


def test_field_balanced_replacement_loss_equalizes_fields():
    labels = torch.tensor([[99, 1, 2, 2]])
    attention_mask = torch.ones_like(labels)
    field_ids = torch.tensor([[-1, 0, 1, 1]])
    logits = torch.tensor(
        [[[0.0, 4.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 0.0]]]
    )
    loss = field_balanced_replacement_loss(
        logits=logits,
        labels=labels,
        attention_mask=attention_mask,
        field_ids=field_ids,
        copy_token_id=99,
        field_count=2,
    )
    token_losses = torch.nn.functional.cross_entropy(
        logits[0], labels[0, 1:], reduction="none"
    )
    expected = 0.5 * (token_losses[0] + token_losses[1:].mean())
    assert torch.allclose(loss, expected)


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


def test_replacement_collator_keeps_ragged_spans_as_a_model_input():
    collator = ReplacementRegenDataCollator(
        tokenizer=_tokenizer(), encoder_tokenizer=_tokenizer(), mlm=False
    )
    rows = _replacement_rows()
    batch = collator(rows)

    # edit_spans is a *model* input: the canvas pass consumes it directly, so
    # it must not be swept into other_fields with the bookkeeping columns.
    assert batch["edit_spans"] == [rows[0]["edit_spans"], []]
    assert batch["input_ids"].shape == batch["labels"].shape == (2, 3)
    assert batch["labels"][1].tolist() == [9, -100, -100]
    # Aligned field IDs are meaningless when the targets are not aligned.
    assert "replacement_field_ids" not in batch["other_fields"]
    assert batch["other_fields"]["target_input_ids"] == [
        rows[0]["target_input_ids"],
        rows[1]["target_input_ids"],
    ]


def test_replacement_collator_matches_independent_padding():
    """Pin the tensors against a direct pad, so the native chain cannot drift."""
    tokenizer = _tokenizer()
    collator = ReplacementRegenDataCollator(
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


def test_replacement_collator_requires_edit_spans():
    collator = ReplacementRegenDataCollator(
        tokenizer=_tokenizer(), encoder_tokenizer=_tokenizer(), mlm=False
    )
    with pytest.raises(ValueError, match="missing edit_spans"):
        collator([{"input_ids": [2], "labels": [9], "encoder_input_ids": [2]}])


def test_aligned_conditioned_collator_still_derives_field_ids():
    """The replacement subclass must not change its parent's contract."""
    collator = ProfileConditionedRegenDataCollator(
        tokenizer=_tokenizer(), encoder_tokenizer=_tokenizer(), mlm=False
    )
    batch = collator(
        [
            {
                "input_ids": [2, 3],
                "labels": [9, 3],
                "pii_positions": {"name": [1]},
                "encoder_input_ids": [2, 3],
            }
        ]
    )
    assert batch["other_fields"]["replacement_field_ids"] == [[-1, 0]]
