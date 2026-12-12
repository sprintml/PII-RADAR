"""Per-type and per-span masks the detection evaluation derives from a collated batch."""

import pytest
import torch

from src.edit_regen.evaluation.regen.masks import _pii_type_masks, _pii_type_spans


def _type_masks(pii_positions, valid_mask, edit_mask, padding_side="right"):
    return _pii_type_masks(
        batch={"other_fields": {"pii_positions": pii_positions}},
        valid_mask=torch.tensor(valid_mask),
        edit_mask=torch.tensor(edit_mask),
        padding_side=padding_side,
    )


@pytest.mark.parametrize(
    ("padding_side", "valid_mask", "edit_mask", "expected_name"),
    [
        (
            "left",
            [[True, True, True], [False, True, True]],
            [[False, True, True], [False, True, False]],
            [[False, False, False], [False, True, False]],
        ),
        (
            "right",
            [[True, True, True], [True, True, False]],
            [[False, True, True], [True, False, False]],
            [[False, False, False], [True, False, False]],
        ),
    ],
)
def test_pii_type_masks_align_unpadded_positions_with_padding(
    padding_side, valid_mask, edit_mask, expected_name
):
    masks, off_target = _type_masks(
        [{"email": [1], "phone": [2]}, {"name": [0]}], valid_mask, edit_mask, padding_side
    )
    assert masks["name"].tolist() == expected_name
    assert masks["email"].sum().item() == 1
    assert masks["phone"].sum().item() == 1
    assert off_target == {}


@pytest.mark.parametrize(
    ("positions", "edit_mask", "match"),
    [
        pytest.param({"email": [1]}, [[False, True, True]], "exactly match", id="annotation-misses-an-edit"),
        pytest.param({"email": [1, 2]}, [[False, True, False]], "partly edits", id="type-is-half-edited"),
    ],
)
def test_pii_type_masks_reject_annotations_that_disagree_with_the_edits(positions, edit_mask, match):
    with pytest.raises(ValueError, match=match):
        _type_masks([positions], [[True, True, True]], edit_mask)


def test_pii_type_masks_separate_annotated_types_the_editor_copies():
    targeted, off_target = _type_masks(
        [{"email": [1], "time": [2]}], [[True, True, True]], [[False, True, False]]
    )
    assert list(targeted) == ["email"]
    assert off_target["time"].tolist() == [[False, False, True]]


def test_pii_type_masks_accept_a_document_with_no_annotated_pii():
    """A pure negative contributes only copy tokens, which is the point of it.

    ``ai4privacy_english_10k_with_negatives`` batches such records beside
    annotated ones, so the union check has to tolerate an empty annotation
    rather than read it as an annotation that fails to cover its edits.
    """
    targeted, off_target = _type_masks(
        [{"email": [1], "time": [2]}, {}],
        [[True, True, True], [True, True, True]],
        [[False, True, False], [False, False, False]],
    )
    assert targeted["email"].tolist() == [[False, True, False], [False, False, False]]
    assert off_target["time"].tolist() == [[False, False, True], [False, False, False]]


@pytest.mark.parametrize(
    ("padding_side", "valid_mask", "expected"),
    [
        ("left", [[True] * 4, [False, False, True, True]], [(0, (0, 1)), (1, (2,))]),
        ("right", [[True] * 4, [True, True, False, False]], [(0, (0, 1)), (1, (0,))]),
    ],
)
def test_pii_type_spans_align_with_padding(padding_side, valid_mask, expected):
    spans = _pii_type_spans(
        batch={"other_fields": {"pii_spans": [{"EMAIL": [[0, 1]]}, {"EMAIL": [[0]]}]}},
        valid_mask=torch.tensor(valid_mask),
        padding_side=padding_side,
        keep_types={"EMAIL"},
    )
    assert spans == {"EMAIL": expected}


def test_pii_type_spans_require_the_dataset_to_emit_them():
    with pytest.raises(ValueError, match="pii_spans"):
        _pii_type_spans(
            batch={"other_fields": {"pii_positions": [{"EMAIL": [0]}]}},
            valid_mask=torch.tensor([[True, True]]),
            padding_side="right",
            keep_types={"EMAIL"},
        )
