"""The copy-gate evaluation: whole-PII scoring, the threshold sweep, and selection."""

from types import SimpleNamespace

import pytest
import torch

from src.edit_regen.evaluation.regen.gate import (
    DEGENERATE_FPR,
    DEGENERATE_RECALL,
    VALIDATION_TASK,
    _covered_spans,
    _false_positive_runs,
    eligible_thresholds,
    evaluate_gate_model,
    select_validation_threshold,
)

COPY_ID = 100
EDIT, COPY = -3.0, 3.0  # logits: p(copy) is sigmoid(3) ~ 0.953 or sigmoid(-3) ~ 0.047


class _GateStub:
    """A gate whose verdict per token is fixed, so the scoring is what is tested."""

    training = False
    copy_token_id = COPY_ID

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
        return SimpleNamespace(out_features=COPY_ID)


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


def _score(logits, dataset, **options):
    return evaluate_gate_model(
        model=_GateStub(torch.tensor(logits)),
        dataset=dataset,
        collator=_PassthroughCollator(),
        device="cpu",
        show_progress=False,
        **options,
    )


def test_a_pii_counts_only_when_all_of_its_tokens_are_detected():
    """Three tokens of a four-token PII is a miss, not three quarters of a hit."""
    predicted_edit = torch.tensor([[[True], [True], [True], [False]]])
    assert _covered_spans([(0, (0, 1, 2, 3))], predicted_edit=predicted_edit).tolist() == [0]
    assert _covered_spans([(0, (0, 1, 2))], predicted_edit=predicted_edit).tolist() == [1]
    assert _covered_spans([], predicted_edit=predicted_edit).tolist() == [0]


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        pytest.param(
            [False, True, True, False, True, False],
            1,
            id="one-run-over-the-pii-and-one-over-copy-tokens-only-the-second-is-spurious",
        ),
        # A run covering only part of the PII is already a false negative;
        # charging precision for the same miss would double count one mistake.
        pytest.param([False, True, False, False, False, False], 0, id="run-over-part-of-the-pii"),
        pytest.param(
            [False, True, True, True, False, False], 0, id="run-spilling-into-neighboring-copy-tokens"
        ),
        pytest.param([False] * 6, 0, id="no-predicted-edit"),
    ],
)
def test_false_positives_count_predicted_runs_that_touch_no_annotated_pii(predicted, expected):
    runs = _false_positive_runs(
        predicted_edit=torch.tensor([predicted]).unsqueeze(-1),
        valid_mask=torch.tensor([[True] * 6]),
        edit_mask=torch.tensor([[False, True, True, False, False, False]]),
    )
    assert runs.tolist() == [expected]


def test_gate_scoring_counts_whole_pii_and_spurious_runs():
    """Two documents, one PII each: one found in full, one missing a token.

    Document 0 holds a three-token EMAIL at 1..3 and the gate marks only 1 and
    2, so the EMAIL is a false negative even though two thirds of it was found.
    It also edits token 5, a copy target adjacent to nothing annotated, which
    is the one false positive. Document 1's two-token EMAIL is marked in full
    and is the one true positive.
    """
    dataset = [
        {
            "input_ids": [1, 2, 3, 4, 5, 6],
            "labels": [COPY_ID, 2, 3, 4, COPY_ID, COPY_ID],
            "pii_positions": {"EMAIL": [1, 2, 3]},
            "pii_spans": {"EMAIL": [[1, 2, 3]]},
        },
        {
            "input_ids": [1, 2, 3, 4, 5, 6],
            "labels": [COPY_ID, COPY_ID, 3, 4, COPY_ID, COPY_ID],
            "pii_positions": {"EMAIL": [2, 3]},
            "pii_spans": {"EMAIL": [[2, 3]]},
        },
    ]
    logits = [
        [[COPY], [EDIT], [EDIT], [COPY], [COPY], [EDIT]],
        [[COPY], [COPY], [EDIT], [EDIT], [COPY], [COPY]],
    ]

    row = _score(logits, dataset, batch_size=2)["thresholds"][0]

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

    Below the gate's own probabilities nothing is marked and the EMAIL is
    missed; above them everything is marked, so it is found -- and that upper
    end is exactly the constant classifier the eligibility rule exists to keep
    out of a selection.
    """
    dataset = [
        {
            "input_ids": [1, 2, 3],
            "labels": [COPY_ID, 2, COPY_ID],
            "pii_positions": {"EMAIL": [1]},
            "pii_spans": {"EMAIL": [[1]]},
        },
    ]
    # p(copy) is ~0.953 on the copy tokens and ~0.047 on the edit one, so 0.01
    # marks nothing and 0.99 marks everything.
    result = _score([[[COPY], [EDIT], [COPY]]], dataset, batch_size=1, thresholds=(0.01, 0.5, 0.99))

    rows = {row["copy_threshold"]: row for row in result["thresholds"]}
    assert sorted(rows) == [0.01, 0.5, 0.99]
    assert [rows[t]["recall"] for t in (0.01, 0.5, 0.99)] == [0.0, 1.0, 1.0]
    # Per-type recall is swept too, not just the aggregate.
    assert [rows[t]["pii_type_metrics"]["EMAIL"]["recall"] for t in (0.01, 0.5)] == [0.0, 1.0]
    # At 0.99 the gate edits both copy tokens as well: recall is 1 because the
    # classifier is constant, which is what `fpr` is there to say.
    assert rows[0.99]["fpr"] == 1.0
    assert rows[0.5]["fpr"] == 0.0
    assert [row["copy_threshold"] for row in eligible_thresholds(rows.values())] == [0.5]


def test_selection_refuses_a_sweep_with_no_usable_threshold():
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


def test_degenerate_gate_thresholds_are_the_recorded_ones():
    """An all-edit classifier scores well on a PII-dense benchmark and is still
    a failed detector, so these bounds gate checkpoint selection."""
    assert DEGENERATE_FPR == 0.98
    assert DEGENERATE_RECALL == 0.005
