"""Two-pass span replacement: canvas construction, span losses, and forward.

The canvas is built from source coordinates alone, so the slot count can never
reveal a target length. Targets enter only afterwards, to supervise the slots.
PAD serves as both the CE stop token and the CTC blank, so the objective adds
no parameter, embedding row, or output head, and the checkpoint ABI is
unchanged.
"""

import pytest
import torch
from transformers import Qwen3Config

from src.edit_regen.models.losses import span_ce_loss, span_ctc_loss
from src.edit_regen.models.profile_conditioned_regen import (
    ProfileConditionedQwen3RegenLM,
    ReplacementRegenOutput,
)
from src.edit_regen.models.regen import RegenLMOutput
from src.edit_regen.models.replacement_canvas import (
    collapse_ctc,
    contiguous_spans,
    decode_span,
    make_canvas,
)


class TinyEncoder(torch.nn.Module):
    def __init__(self, vocabulary=11, width=6):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocabulary, width)

    def forward(self, input_ids, attention_mask):
        weights = attention_mask.unsqueeze(-1)
        pooled = (self.embedding(input_ids) * weights).sum(1) / weights.sum(1)
        return pooled.unsqueeze(1)


class TinyConditionedModel(torch.nn.Module):
    """Small differentiable backbone with the same frozen/trainable boundary.

    It borrows the production replacement methods verbatim, so these tests
    exercise the shipped code rather than a copy of it, without paying for a
    real 152k-row vocabulary projection.
    """

    copy_token_id = 10

    forward = ProfileConditionedQwen3RegenLM.forward
    _forward_replacement = ProfileConditionedQwen3RegenLM._forward_replacement
    forward_replacement_canvas = (
        ProfileConditionedQwen3RegenLM.forward_replacement_canvas
    )
    _attach_replacement_objective = (
        ProfileConditionedQwen3RegenLM._attach_replacement_objective
    )

    def __init__(self, objective="ctc", canvas_slots=6, slot_token_id=0):
        super().__init__()
        self.encoder = TinyEncoder()
        self.projector = torch.nn.Linear(6, 6, bias=False)
        self.embedding = torch.nn.Embedding(11, 6)
        self.backbone = torch.nn.Linear(6, 6, bias=False)
        self.lora_A = torch.nn.Parameter(torch.randn(2, 6) * 0.1)
        self.lora_B = torch.nn.Parameter(torch.randn(6, 2) * 0.1)
        self.copy_gate = torch.nn.Linear(6, 1)
        self.unembedding = torch.nn.Linear(6, 11, bias=False)
        self.requires_grad_(False)
        self.lora_A.requires_grad_(True)
        self.lora_B.requires_grad_(True)
        self.copy_gate.requires_grad_(True)
        self.seen_backbone_inputs = []
        self._attach_replacement_objective(objective, canvas_slots, slot_token_id)

    def get_output_embeddings(self):
        return self.unembedding

    def forward_backbone(self, input_ids, attention_mask, profile_code):
        self.seen_backbone_inputs.append(
            (
                input_ids.detach().clone(),
                attention_mask.detach().clone(),
                profile_code.detach().clone(),
            )
        )
        hidden = self.embedding(input_ids) + self.projector(profile_code)
        context = (hidden * attention_mask.unsqueeze(-1)).sum(1, keepdim=True)
        context = context / attention_mask.sum(1, keepdim=True).unsqueeze(-1)
        hidden = hidden + context
        return torch.tanh(
            self.backbone(hidden) + hidden @ self.lora_A.T @ self.lora_B.T
        )


def _tiny_batch():
    return {
        "input_ids": torch.tensor([[0, 0, 1, 2, 3], [1, 2, 3, 4, 5], [0, 0, 7, 8, 9]]),
        "attention_mask": torch.tensor(
            [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 1, 1, 1]]
        ),
        "labels": torch.tensor(
            [
                [-100, -100, 10, 2, 10],
                [10, 10, 10, 10, 10],
                [-100, -100, 7, 8, 10],
            ]
        ),
        "encoder_input_ids": torch.tensor([[1, 2], [3, 4], [5, 6]]),
        "encoder_attention_mask": torch.ones((3, 2), dtype=torch.long),
        "edit_spans": [
            [{"source_start": 1, "source_end": 2, "target_ids": [4, 4, 5]}],
            [],
            [{"source_start": 0, "source_end": 2, "target_ids": [6]}],
        ],
    }


def _qwen_config():
    return Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=16,
        tie_word_embeddings=True,
        use_cache=False,
    )


@pytest.mark.parametrize("objective", ["ctc", "ce"])
def test_replacement_forward_backprop_preserves_architecture_and_frozen_weights(
    objective,
):
    torch.manual_seed(7)
    model = TinyConditionedModel(objective=objective)
    inventory = {
        name: (id(parameter), tuple(parameter.shape), parameter.requires_grad)
        for name, parameter in model.named_parameters()
    }
    frozen = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }
    batch = _tiny_batch()
    outputs = model(**batch)

    assert isinstance(outputs, ReplacementRegenOutput)
    assert outputs.target_tokens == 4
    assert outputs.supervised_tokens == (6 if objective == "ce" else 4)
    assert outputs.copy_logits.shape == batch["input_ids"].shape
    assert outputs.counts.sum() == 11  # Padding excluded; no-edit row retained.
    assert len(model.seen_backbone_inputs) == 2

    canvas_ids, canvas_mask, canvas_profiles = model.seen_backbone_inputs[1]
    assert canvas_ids.tolist() == [
        [1, 2, 0, 0, 0, 0, 0, 0, 3],
        [7, 8, 0, 0, 0, 0, 0, 0, 9],
    ]
    # Output PAD slots are visible; batch padding is not.
    assert canvas_mask.all()
    # The profile is encoded once and re-sliced, never re-encoded.
    assert torch.equal(canvas_profiles, model.seen_backbone_inputs[0][2][[0, 2]])

    # Both gate losses reach the gate, and the checkpointed replacement branch
    # reaches the adapters through the frozen vocabulary head.
    for name in ("copy_loss", "edit_loss"):
        loss = getattr(outputs, name)
        assert torch.isfinite(loss) and loss > 0
        (gradient,) = torch.autograd.grad(
            loss, (model.copy_gate.weight,), retain_graph=True
        )
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    span_gradients = torch.autograd.grad(
        outputs.token_loss, (model.lora_A, model.lora_B), retain_graph=True
    )
    assert all(
        torch.isfinite(g).all() and g.abs().sum() > 0 for g in span_gradients
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.01
    )
    (
        0.1 * outputs.copy_loss + outputs.edit_loss + outputs.token_loss
    ).backward()
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if name in frozen
    )
    optimizer.step()
    assert all(
        torch.equal(dict(model.named_parameters())[name], value)
        for name, value in frozen.items()
    )
    assert inventory == {
        name: (id(parameter), tuple(parameter.shape), parameter.requires_grad)
        for name, parameter in model.named_parameters()
    }


@pytest.mark.parametrize("objective", ["ctc", "ce"])
def test_replacement_forward_handles_entirely_negative_batch_without_second_pass(
    objective,
):
    torch.manual_seed(8)
    model = TinyConditionedModel(objective=objective)
    batch = _tiny_batch()
    batch["labels"] = torch.where(batch["attention_mask"].bool(), 10, -100)
    batch["edit_spans"] = [[], [], []]
    outputs = model(**batch)

    assert outputs.token_loss.item() == outputs.edit_loss.item() == 0
    assert outputs.target_tokens == 0
    assert len(model.seen_backbone_inputs) == 1
    # A graph-connected zero keeps every rank's backward collective aligned.
    (outputs.copy_loss + outputs.edit_loss + outputs.token_loss).backward()
    assert model.copy_gate.weight.grad.abs().sum() > 0


def test_replacement_forward_without_labels_returns_only_gate_logits():
    model = TinyConditionedModel()
    batch = _tiny_batch()
    del batch["labels"]
    outputs = model(**batch)
    assert set(outputs) == {"copy_logits"}


def test_null_objective_keeps_the_aligned_forward_and_rejects_spans():
    torch.manual_seed(5)
    model = ProfileConditionedQwen3RegenLM(_qwen_config()).eval()

    class Encoder(torch.nn.Module):
        output_dim = 4
        output_slots = 1

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            return input_ids.float().unsqueeze(1)

    model.encoder = Encoder()
    model.projector = torch.nn.Linear(4, 8, bias=False)
    model.trainable_components = ("copy_gate",)
    assert model.replacement_objective is None

    outputs = model(
        input_ids=torch.tensor([[2, 3, 4]]),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        encoder_input_ids=torch.tensor([[1, 2, 3, 4]]),
    )
    assert isinstance(outputs, RegenLMOutput)

    with pytest.raises(ValueError, match="replacement_objective"):
        model(
            input_ids=torch.tensor([[2, 3, 4]]),
            attention_mask=torch.ones((1, 3), dtype=torch.long),
            encoder_input_ids=torch.tensor([[1, 2, 3, 4]]),
            edit_spans=[[]],
        )
    with pytest.raises(ValueError, match="requires a replacement objective"):
        model.forward_replacement_canvas(
            input_ids=torch.tensor([[2, 3, 4]]),
            attention_mask=torch.ones((1, 3), dtype=torch.long),
            profile_code=torch.zeros(1, 1, 4),
            edit_spans=[[]],
        )


@pytest.mark.parametrize(
    "objective, slots, slot_token_id, message",
    [
        ("bogus", 6, 0, "Unknown replacement objective"),
        ("ctc", 0, 0, "must be positive"),
        ("ctc", 6, None, "needs a slot token"),
        ("ctc", 6, 11, "existing output-vocabulary token"),
    ],
)
def test_replacement_settings_reject_impossible_contracts(
    objective, slots, slot_token_id, message
):
    with pytest.raises(ValueError, match=message):
        TinyConditionedModel(
            objective=objective, canvas_slots=slots, slot_token_id=slot_token_id
        )


def test_canvas_independent_of_target_and_preserves_source():
    spans = [{"source_start": 1, "source_end": 3, "target_ids": [6]}]
    short = make_canvas([1, 2, 3, 4], spans, canvas_slots=8, slot_token_id=0)
    spans[0]["target_ids"] = list(range(50))
    assert make_canvas([1, 2, 3, 4], spans, canvas_slots=8, slot_token_id=0) == short
    assert short == ([1, 2, 3] + [0] * 8 + [4], [(3, 11)])


def test_ctc_repeat_blank_and_variable_length_gradients():
    assert collapse_ctc([0, 1, 1, 0, 1, 2, 2, 0], 0) == [1, 1, 2]
    projection = torch.nn.Linear(5, 7, bias=False).requires_grad_(False)
    hidden = torch.randn(8, 5, requires_grad=True)
    loss = span_ctc_loss(hidden, [1, 1, 2], projection, 0)
    loss.backward()
    assert torch.isfinite(loss)
    assert hidden.grad.abs().sum() > 0
    assert projection.weight.grad is None
    with pytest.raises(ValueError, match="needs 4 slots"):
        span_ctc_loss(hidden[:3], [1, 1, 2], projection, 0)
    with pytest.raises(ValueError, match="blank must not occur"):
        span_ctc_loss(hidden, [1, 0], projection, 0)


def test_reject_overlapping_source_spans():
    with pytest.raises(ValueError, match="nonoverlapping"):
        make_canvas(
            [1, 2, 3],
            [
                {"source_start": 0, "source_end": 2},
                {"source_start": 1, "source_end": 3},
            ],
            canvas_slots=8,
            slot_token_id=0,
        )
    assert contiguous_spans([False, True, True, False, True]) == [
        {"source_start": 1, "source_end": 3},
        {"source_start": 4, "source_end": 5},
    ]


def test_ce_supervises_repeated_target_and_stop_but_ignores_tail():
    torch.manual_seed(12)
    hidden = torch.randn(8, 5, requires_grad=True)
    projection = torch.nn.Linear(5, 7, bias=False).requires_grad_(False)
    loss = span_ce_loss(hidden, [1, 1, 2], projection, 0)
    expected = -projection(hidden[:4]).float().log_softmax(-1)[
        torch.arange(4), torch.tensor([1, 1, 2, 0])
    ].sum()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert hidden.grad[:4].abs().sum() > 0
    assert hidden.grad[4:].count_nonzero() == 0
    assert projection.weight.grad is None
    assert decode_span([1, 1, 2, 0, 3, 3], 0, "ce") == [1, 1, 2]
    assert decode_span([0, 1, 2], 0, "ce") == []
    assert decode_span([1, 1, 2], 0, "ce") == [1, 1, 2]
    with pytest.raises(ValueError, match="plus stop needs 4 slots"):
        span_ce_loss(hidden[:3], [1, 1, 2], projection, 0)
    with pytest.raises(ValueError, match="stop token must not occur"):
        span_ce_loss(hidden, [1, 0], projection, 0)


def test_unknown_objective_is_rejected_by_the_decoder():
    with pytest.raises(ValueError, match="Unknown replacement objective"):
        decode_span([1, 2], 0, "greedy")
