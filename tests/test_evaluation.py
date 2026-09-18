from types import SimpleNamespace

import pytest
import torch

from src.edit_regen.evaluation.regen.masks import _pii_type_masks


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


def test_token_spans_keep_each_annotated_pii_apart():
    """Two occurrences of one type are two PII, not one merged set of tokens."""
    from src.edit_regen.data.pii_positions import (
        token_positions_for_spans,
        token_spans_for_spans,
    )

    offsets = [(0, 4), (4, 8), (9, 13), (13, 17), (18, 20)]
    annotations = {"EMAIL": [(0, 8), (9, 17)], "TIME": [(18, 20)]}
    grouped = token_spans_for_spans(offsets, annotations)
    assert grouped == {"EMAIL": [[0, 1], [2, 3]], "TIME": [[4]]}
    # The flattened view stays exactly the union of the grouped one, so the
    # masks and the spans cannot disagree about which tokens are annotated.
    flat = token_positions_for_spans(offsets, annotations)
    for key, spans in grouped.items():
        assert sorted({p for span in spans for p in span}) == flat[key]


def test_token_spans_merge_annotations_that_share_a_token():
    """One token cannot be two detections, so overlapping spans are one PII."""
    from src.edit_regen.data.pii_positions import token_spans_for_spans

    offsets = [(0, 4), (4, 8)]
    assert token_spans_for_spans(offsets, {"EMAIL": [(0, 6), (5, 8)]}) == {
        "EMAIL": [[0, 1]]
    }


@pytest.mark.parametrize(
    ("padding_side", "valid_mask", "expected"),
    [
        ("left", [[True] * 4, [False, False, True, True]], [(0, (0, 1)), (1, (2,))]),
        ("right", [[True] * 4, [True, True, False, False]], [(0, (0, 1)), (1, (0,))]),
    ],
)
def test_pii_type_spans_align_with_padding(padding_side, valid_mask, expected):
    from src.edit_regen.evaluation.regen.masks import _pii_type_spans

    spans = _pii_type_spans(
        batch={"other_fields": {"pii_spans": [{"EMAIL": [[0, 1]]}, {"EMAIL": [[0]]}]}},
        valid_mask=torch.tensor(valid_mask),
        padding_side=padding_side,
        keep_types={"EMAIL"},
    )
    assert spans == {"EMAIL": expected}


def test_pii_type_spans_require_the_dataset_to_emit_them():
    from src.edit_regen.evaluation.regen.masks import _pii_type_spans

    with pytest.raises(ValueError, match="pii_spans"):
        _pii_type_spans(
            batch={"other_fields": {"pii_positions": [{"EMAIL": [0]}]}},
            valid_mask=torch.tensor([[True, True]]),
            padding_side="right",
            keep_types={"EMAIL"},
        )


def test_a_pii_counts_only_when_all_of_its_tokens_are_detected():
    """Three tokens of a four-token PII is a miss, not three quarters of a hit."""
    from src.edit_regen.evaluation.regen.gate import _covered_spans

    predicted_edit = torch.tensor([[[True], [True], [True], [False]]])
    assert _covered_spans(
        [(0, (0, 1, 2, 3))], predicted_edit=predicted_edit
    ).tolist() == [0]
    assert _covered_spans(
        [(0, (0, 1, 2))], predicted_edit=predicted_edit
    ).tolist() == [1]
    assert _covered_spans([], predicted_edit=predicted_edit).tolist() == [0]


def test_false_positives_count_predicted_runs_that_touch_no_annotated_pii():
    from src.edit_regen.evaluation.regen.gate import _false_positive_runs

    valid_mask = torch.tensor([[True] * 6])
    edit_mask = torch.tensor([[False, True, True, False, False, False]])

    def runs(predicted):
        return _false_positive_runs(
            predicted_edit=torch.tensor(predicted).unsqueeze(-1),
            valid_mask=valid_mask,
            edit_mask=edit_mask,
        ).tolist()

    # One run over the PII, one over copy tokens: only the second is spurious.
    assert runs([[False, True, True, False, True, False]]) == [1]
    # A run covering only part of the PII is already a false negative; charging
    # precision for the same miss would double count one mistake.
    assert runs([[False, True, False, False, False, False]]) == [0]
    # Nor does spilling out of the PII into neighbouring copy tokens add one.
    assert runs([[False, True, True, True, False, False]]) == [0]
    assert runs([[False, False, False, False, False, False]]) == [0]


class _GateStub:
    """A gate whose verdict per token is fixed, so the scoring is what is tested."""

    training = False
    copy_token_id = 100

    def __init__(self, logits):
        self._logits = logits

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def forward_backbone(self, input_ids, attention_mask):
        return self._logits

    def copy_gate(self, hidden):
        return hidden

    def get_output_embeddings(self):
        return SimpleNamespace(out_features=100)


class _PassthroughCollator:
    """Collate already-padded rows, keeping the annotations the masks need."""

    tokenizer = SimpleNamespace(padding_side="right")

    def __call__(self, features):
        return {
            "input_ids": torch.tensor([f["input_ids"] for f in features]),
            "attention_mask": torch.ones(
                (len(features), len(features[0]["input_ids"])), dtype=torch.long
            ),
            "labels": torch.tensor([f["labels"] for f in features]),
            "other_fields": {
                "pii_positions": [f["pii_positions"] for f in features],
                "pii_spans": [f["pii_spans"] for f in features],
            },
        }


def test_gate_scoring_counts_whole_pii_and_spurious_runs():
    """Two documents, one PII each: one found in full, one missing a token.

    Document 0 holds a three-token EMAIL at 1..3 and the gate marks only 1 and
    2, so the EMAIL is a false negative even though two thirds of it was found
    -- the old token-level score called that two true positives and one false
    negative. It also edits token 5, a copy target adjacent to nothing
    annotated, which is the one false positive. Document 1's two-token EMAIL is
    marked in full and is the one true positive.
    """
    from src.edit_regen.evaluation.regen.gate import evaluate_gate_model

    copy_id = _GateStub.copy_token_id
    dataset = [
        {
            "input_ids": [1, 2, 3, 4, 5, 6],
            "labels": [copy_id, 2, 3, 4, copy_id, copy_id],
            "pii_positions": {"EMAIL": [1, 2, 3]},
            "pii_spans": {"EMAIL": [[1, 2, 3]]},
        },
        {
            "input_ids": [1, 2, 3, 4, 5, 6],
            "labels": [copy_id, copy_id, 3, 4, copy_id, copy_id],
            "pii_positions": {"EMAIL": [2, 3]},
            "pii_spans": {"EMAIL": [[2, 3]]},
        },
    ]
    edit, copy = -3.0, 3.0
    logits = torch.tensor(
        [
            [[copy], [edit], [edit], [copy], [copy], [edit]],
            [[copy], [copy], [edit], [edit], [copy], [copy]],
        ]
    )

    result = evaluate_gate_model(
        model=_GateStub(logits), dataset=dataset, collator=_PassthroughCollator(),
        device="cpu", batch_size=2, show_progress=False,
    )
    row = result["thresholds"][0]
    assert (row["true_positives"], row["false_negatives"]) == (1, 1)
    assert row["recall"] == 0.5
    # The run over tokens 1..2 partly covers an annotated EMAIL, so it is not
    # charged again here; only the lone run on token 5 is spurious.
    assert row["false_positives"] == 1
    assert row["precision"] == 0.5
    # fpr stays a token rate: one of the seven copy-target tokens was edited.
    assert row["false_positive_tokens"] == 1
    assert row["fpr"] == pytest.approx(1 / 7)
    types = row["pii_type_metrics"]["EMAIL"]
    assert (types["true_positives"], types["false_negatives"]) == (1, 1)
    assert types["edit_count"] == 2 and types["sample_count"] == 2


def test_the_sweep_scores_every_type_at_every_threshold():
    """One pass, one row per threshold, per-type recall inside each of them.

    The same two documents as above. Below the gate's own probabilities nothing
    is marked and both EMAIL are missed; above them everything is marked, so
    both are found -- and that upper end is exactly the constant classifier the
    eligibility rule exists to keep out of a selection.
    """
    from src.edit_regen.evaluation.regen.gate import (
        eligible_thresholds,
        evaluate_gate_model,
    )

    copy_id = _GateStub.copy_token_id
    dataset = [
        {
            "input_ids": [1, 2, 3],
            "labels": [copy_id, 2, copy_id],
            "pii_positions": {"EMAIL": [1]},
            "pii_spans": {"EMAIL": [[1]]},
        },
    ]
    # p(copy) is sigmoid(3) ~ 0.953 on the copy tokens, sigmoid(-3) ~ 0.047 on
    # the edit one, so 0.01 marks nothing and 0.99 marks everything.
    logits = torch.tensor([[[3.0], [-3.0], [3.0]]])

    result = evaluate_gate_model(
        model=_GateStub(logits), dataset=dataset, collator=_PassthroughCollator(),
        device="cpu", batch_size=1, show_progress=False,
        thresholds=(0.01, 0.5, 0.99),
    )
    rows = {row["copy_threshold"]: row for row in result["thresholds"]}
    assert sorted(rows) == [0.01, 0.5, 0.99]
    assert [rows[t]["recall"] for t in (0.01, 0.5, 0.99)] == [0.0, 1.0, 1.0]
    # Per-type recall is swept too, not just the aggregate.
    assert [rows[t]["pii_type_metrics"]["EMAIL"]["recall"] for t in (0.01, 0.5)] == [
        0.0,
        1.0,
    ]
    # At 0.99 the gate edits both copy tokens as well: recall is 1 because the
    # classifier is constant, which is what `fpr` is there to say.
    assert rows[0.99]["fpr"] == 1.0
    assert rows[0.5]["fpr"] == 0.0
    assert [row["copy_threshold"] for row in eligible_thresholds(rows.values())] == [
        0.5
    ]


def test_selection_refuses_a_sweep_with_no_usable_threshold():
    from src.edit_regen.evaluation.regen.gate import (
        VALIDATION_TASK,
        select_validation_threshold,
    )

    def row(threshold, recall, fpr):
        return {"copy_threshold": threshold, "recall": recall, "fpr": fpr, "f1": 0.9}

    # The all-edit end wins on f1 over a wide grid, so it has to be excluded
    # before the maximum is taken rather than after.
    result = {
        "dataset": {"task": VALIDATION_TASK},
        "thresholds": [row(0.5, 0.6, 0.02), row(0.99, 1.0, 0.99)],
    }
    assert select_validation_threshold(result)["copy_threshold"] == 0.5
    result["thresholds"] = [row(0.99, 1.0, 0.99), row(0.01, 0.0, 0.0)]
    with pytest.raises(ValueError, match="degenerate"):
        select_validation_threshold(result)


def test_every_task_records_the_grid_and_always_holds_the_fixed_threshold():
    """Recording a curve on a holdout is not selecting a threshold on it."""
    from src.edit_regen.evaluation.regen.detection import _resolve_thresholds

    assert _resolve_thresholds(thresholds=(0.25, 0.75), selection=None) == (
        0.25,
        0.5,
        0.75,
    )
    selection = {
        "dataset": {"task": "ai4privacy_pii_masking_300k_english_validation"},
        "thresholds": [
            {"copy_threshold": 0.35, "recall": 0.6, "fpr": 0.02, "f1": 0.7}
        ],
    }
    assert _resolve_thresholds(thresholds=(0.9,), selection=selection) == (
        0.35,
        0.5,
        0.9,
    )
