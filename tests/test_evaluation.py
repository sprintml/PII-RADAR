from types import SimpleNamespace

import pytest
import torch

from src.edit_regen.evaluation.regen import (
    CopyEditMetrics,
    _output_path,
    _pii_type_masks,
    evaluate_profile_conditioned_regen,
    evaluate_regen_copy_gate,
)


def test_copy_edit_metrics_are_internally_consistent():
    metrics = CopyEditMetrics()
    metrics.update(
        predicted_copy=torch.tensor([[True, False, False, True]]),
        copy_mask=torch.tensor([[True, True, False, False]]),
        edit_mask=torch.tensor([[False, False, True, True]]),
    )
    result = metrics.to_dict()
    assert result["sample_count"] == 1
    assert result["token_count"] == 4
    assert result["true_positives"] + result["false_negatives"] == result["edit_count"]
    assert result["true_negatives"] + result["false_positives"] == result["copy_count"]
    assert result["tpr"] == 0.5
    assert result["tnr"] == 0.5


def test_copy_edit_metrics_split_edit_tokens_by_pii_type():
    metrics = CopyEditMetrics()
    predicted_copy = torch.tensor([[True, False, False, True]])
    metrics.update(
        predicted_copy=predicted_copy,
        copy_mask=torch.tensor([[True, True, False, False]]),
        edit_mask=torch.tensor([[False, False, True, True]]),
        pii_type_masks={
            "email": torch.tensor([[False, False, True, True]]),
            "name": torch.tensor([[False, False, True, False]]),
        },
        replacement_correct=torch.tensor([[False, False, True, False]]),
    )

    result = metrics.to_dict()["pii_type_metrics"]
    assert list(result) == ["email", "name"]
    assert result["email"] == {
        "true_positives": 1,
        "false_negatives": 1,
        "sample_count": 1,
        "edit_count": 2,
        "tpr": 0.5,
        "fnr": 0.5,
        "replacement_correct": 1,
        "replacement_count": 2,
        "replacement_accuracy": 0.5,
    }
    assert result["name"]["true_positives"] == 1
    assert result["name"]["replacement_accuracy"] == 1.0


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
    masks, off_target = _pii_type_masks(
        batch={
            "other_fields": {
                "pii_positions": [
                    {"email": [1], "phone": [2]},
                    {"name": [0]},
                ]
            }
        },
        valid_mask=torch.tensor(valid_mask),
        edit_mask=torch.tensor(edit_mask),
        padding_side=padding_side,
    )
    assert masks["name"].tolist() == expected_name
    assert masks["email"].sum().item() == 1
    assert masks["phone"].sum().item() == 1
    assert off_target == {}


def test_pii_type_masks_reject_annotations_that_do_not_cover_edits():
    with pytest.raises(ValueError, match="exactly match"):
        _pii_type_masks(
            batch={"other_fields": {"pii_positions": [{"email": [1]}]}},
            valid_mask=torch.tensor([[True, True, True]]),
            edit_mask=torch.tensor([[False, True, True]]),
            padding_side="right",
        )


def test_pii_type_masks_separate_annotated_types_the_editor_copies():
    targeted, off_target = _pii_type_masks(
        batch={
            "other_fields": {
                "pii_positions": [{"email": [1], "time": [2]}],
            }
        },
        valid_mask=torch.tensor([[True, True, True]]),
        edit_mask=torch.tensor([[False, True, False]]),
        padding_side="right",
    )
    assert list(targeted) == ["email"]
    assert off_target["time"].tolist() == [[False, False, True]]


def test_pii_type_masks_accept_a_document_with_no_annotated_pii():
    """A pure negative contributes only copy tokens, which is the point of it.

    ``ai4privacy_english_10k_with_negatives`` batches such records beside
    annotated ones, so the union check has to tolerate an empty annotation
    rather than read it as an annotation that fails to cover its edits.
    """
    targeted, off_target = _pii_type_masks(
        batch={
            "other_fields": {
                "pii_positions": [{"email": [1], "time": [2]}, {}],
            }
        },
        valid_mask=torch.tensor([[True, True, True], [True, True, True]]),
        edit_mask=torch.tensor([[False, True, False], [False, False, False]]),
        padding_side="right",
    )
    assert targeted["email"].tolist() == [[False, True, False], [False, False, False]]
    assert off_target["time"].tolist() == [[False, False, True], [False, False, False]]


def test_pii_type_masks_reject_a_type_that_is_half_edited():
    with pytest.raises(ValueError, match="partly edits"):
        _pii_type_masks(
            batch={"other_fields": {"pii_positions": [{"email": [1, 2]}]}},
            valid_mask=torch.tensor([[True, True, True]]),
            edit_mask=torch.tensor([[False, True, False]]),
            padding_side="right",
        )


class _EvaluationCollator:
    tokenizer = SimpleNamespace(padding_side="left")

    def __init__(self, *, conditioned=False):
        self.conditioned = conditioned

    def __call__(self, features):
        del features
        batch = {
            "input_ids": torch.tensor([[1, 2, 3], [0, 4, 5]]),
            "attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]]),
            "labels": torch.tensor([[10, 2, 3], [-100, 4, 10]]),
            "other_fields": {
                "pii_positions": [
                    {"email": [1], "phone": [2]},
                    {"name": [0]},
                ]
            },
        }
        if self.conditioned:
            batch.update(
                {
                    "encoder_input_ids": torch.tensor([[1, 2], [1, 0]]),
                    "encoder_attention_mask": torch.tensor([[1, 1], [1, 0]]),
                }
            )
        return batch


class _EvaluationModel:
    copy_token_id = 10

    def __init__(self, *, conditioned=False):
        self.conditioned = conditioned

    def get_output_embeddings(self):
        return SimpleNamespace(out_features=10)

    def eval(self):
        return self

    def generate(self, **kwargs):
        del kwargs
        edit_mask = torch.tensor([[False, False, True], [False, True, False]])
        return SimpleNamespace(edit_mask=edit_mask, sequences=[[1, 2, 9], [4, 5]])


def test_gate_evaluator_reports_per_type_recall():
    metrics = evaluate_regen_copy_gate(
        model=_EvaluationModel(),
        dataset=[0, 1],
        collator=_EvaluationCollator(),
        device="cpu",
        batch_size=2,
        dataloader_num_workers=0,
        show_progress=False,
    ).to_dict()

    assert metrics["pii_type_metrics"]["email"]["tpr"] == 0.0
    assert metrics["pii_type_metrics"]["phone"]["tpr"] == 1.0
    assert "replacement_accuracy" not in metrics["pii_type_metrics"]["phone"]


def test_conditioned_evaluator_scores_the_gate_only():
    metrics = evaluate_profile_conditioned_regen(
        model=_EvaluationModel(conditioned=True),
        dataset=[0, 1],
        collator=_EvaluationCollator(conditioned=True),
        device="cpu",
        batch_size=2,
        dataloader_num_workers=0,
        show_progress=False,
    ).to_dict()
    # Same-value catalog tasks cannot score variable-length replacements, so
    # only the gate is reported; phase=paired scores regeneration end to end.
    assert metrics["pii_type_metrics"]["email"]["tpr"] == 0.0
    assert metrics["pii_type_metrics"]["phone"]["tpr"] == 1.0
    assert metrics["replacement_accuracy"] is None
    assert "replacement_accuracy" not in metrics["pii_type_metrics"]["phone"]


def test_each_evaluation_task_has_a_distinct_output_path(tmp_path):
    checkpoint = "models/smoke/run/model.pth"
    local = _output_path(str(tmp_path), "model", checkpoint, "local_task")
    remote = _output_path(str(tmp_path), "model", checkpoint, "remote_task")
    assert local.name == "local_task_copy_edit_metrics.json"
    assert remote.name == "remote_task_copy_edit_metrics.json"
    assert local != remote
    with pytest.raises(ValueError, match="named by its dataset task"):
        _output_path(str(tmp_path), "model", checkpoint, "")
