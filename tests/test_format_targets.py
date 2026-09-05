import pickle
from dataclasses import FrozenInstanceError

import pytest
import torch
from accelerate.utils import send_to_device
from torch.utils.data import DataLoader

from src.edit_regen.format_verification.targets import (
    FormatTargetsCollator,
    PreparedFormatTargets,
    prepare_format_targets,
)


FIELDS = ("credit_card_number", "cvv")


def _batch():
    return {
        "labels": torch.tensor([[0, 4, -100, 7, 0], [0, 5, 6, 9, 0]]),
        "profile_token_roles": torch.tensor([[0, 2, 2, 0, 0], [0, 2, 2, 2, 0]]),
        "profile_field_ids": torch.tensor([[-1, 0, 0, -1, -1], [-1, 1, 1, 0, -1]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1, 0], [0, 1, 0, 1, 0]]),
    }


def test_prepared_targets_pack_attention_holes_and_masked_field_spans():
    batch = _batch()
    prepared = prepare_format_targets(**batch, field_names=FIELDS)
    assert prepared.batch_shape == (2, 5)
    assert prepared.width == 3
    assert prepared.max_token_id == 9
    assert prepared.field_names == FIELDS
    assert prepared.rows == (
        ((4, -100, 7), (2, 2, 0), (0, 0, -1), frozenset({0})),
        ((5, 9), (2, 2), (1, 0), frozenset({1})),
    )
    # Metadata is a snapshot, independent of later device transfers or edits.
    batch["labels"].fill_(0)
    assert prepared.rows[0][0] == (4, -100, 7)


def test_prepared_targets_default_attention_and_defer_vocabulary_upper_bound():
    batch = _batch()
    batch.pop("attention_mask")
    batch["labels"][0, 0] = 999999
    prepared = prepare_format_targets(**batch, field_names=FIELDS)
    assert prepared.width == 5
    assert prepared.max_token_id == 999999
    assert prepared.rows[1][3] == frozenset()


def test_prepared_targets_are_immutable_pickleable_and_survive_device_dispatch():
    batch = _batch()
    prepared = prepare_format_targets(**batch, field_names=FIELDS)
    assert pickle.loads(pickle.dumps(prepared)) == prepared
    with pytest.raises(FrozenInstanceError):
        prepared.width = 4
    with pytest.raises(TypeError):
        prepared.rows[0][0][0] = 0
    with pytest.raises(AttributeError):
        prepared.rows[0][3].add(1)
    moved = send_to_device({
        **batch, "other_fields": {"_format_targets": prepared},
    }, "meta")
    assert moved["labels"].device.type == "meta"
    assert moved["other_fields"]["_format_targets"] is prepared
    assert not hasattr(prepared, "to")


@pytest.mark.parametrize(
    ("name", "replacement", "message"),
    [
        ("labels", torch.ones(2), "nonempty shape"),
        ("labels", torch.empty(0, 3, dtype=torch.long), "nonempty shape"),
        ("labels", torch.full((2, 5), -1), "unknown token ID"),
        ("labels", torch.ones(2, 5), "integer IDs"),
        ("profile_token_roles", None, "must match"),
        ("profile_token_roles", torch.ones(2, 4, dtype=torch.long), "must match"),
        ("profile_token_roles", torch.full((2, 5), 3), "unknown role"),
        ("profile_field_ids", torch.full((2, 5), 2), "unknown field ID"),
        ("profile_field_ids", torch.full((2, 5), -1), "inconsistent"),
        ("attention_mask", torch.ones(2, 4), "must match"),
        ("attention_mask", torch.full((2, 5), 2), "must be binary"),
        ("attention_mask", torch.zeros(2, 5), "prefix and target canvas"),
    ],
)
def test_prepared_targets_preserve_annotation_validation(name, replacement, message):
    batch = _batch()
    batch[name] = replacement
    with pytest.raises(ValueError, match=message):
        prepare_format_targets(**batch, field_names=FIELDS)


class _Collator:
    tokenizer = "decoder"
    encoder_tokenizer = "encoder"

    def __init__(self):
        self.batch = {**_batch(), "other_fields": {"source_id": ["a", "b"]}}

    def __call__(self, features):
        assert features == [0, 1]
        return self.batch


def test_format_collator_preserves_metadata_attributes_and_pickling():
    underlying = _Collator()
    wrapper = FormatTargetsCollator(underlying, FIELDS)
    batch = wrapper([0, 1])
    assert wrapper.tokenizer == "decoder"
    assert wrapper.encoder_tokenizer == "encoder"
    with pytest.raises(AttributeError):
        wrapper.no_such_attribute
    assert batch["other_fields"]["source_id"] == ["a", "b"]
    assert isinstance(batch["other_fields"]["_format_targets"], PreparedFormatTargets)
    assert "_format_targets" not in underlying.batch["other_fields"]
    restored = pickle.loads(pickle.dumps(wrapper))
    assert restored([0, 1])["other_fields"] == batch["other_fields"]


def test_format_collator_prepares_targets_in_dataloader_workers():
    loader = DataLoader(
        [0, 1], batch_size=2, num_workers=1,
        collate_fn=FormatTargetsCollator(_Collator(), FIELDS),
        multiprocessing_context="spawn",
    )
    batch = next(iter(loader))
    prepared = batch["other_fields"]["_format_targets"]
    assert prepared == prepare_format_targets(**_batch(), field_names=FIELDS)
    assert batch["labels"].device.type == "cpu"
