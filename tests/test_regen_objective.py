"""Single-pass ReGen: upsampled document, gate on the tokens, CTC on the spans.

The document is upsampled once (each token followed by ``upsample_factor - 1``
PAD slots) and read by one backbone pass. The copy gate scores each token's
own position; a span's replacement is CTC-decoded from all of its positions,
so a target may be up to ``upsample_factor`` times the span length. PAD is the
slot filler and the CTC blank, so the objective adds no parameter, embedding
row, or output head.
"""

import pytest
import torch
from transformers import Qwen3Config

from src.edit_regen.models.losses import span_ctc_loss
from src.edit_regen.models.regen import (
    ProfileConditionedQwen3RegenLM,
    RegenLMGenerationOutput,
    RegenLMOutput,
    collapse_ctc,
    contiguous_spans,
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

    It borrows the production objective methods verbatim, so these tests
    exercise the shipped code rather than a copy of it, without paying for a
    real 152k-row vocabulary projection.
    """

    copy_token_id = 10

    forward = ProfileConditionedQwen3RegenLM.forward
    replacement_loss = ProfileConditionedQwen3RegenLM.replacement_loss
    generate = ProfileConditionedQwen3RegenLM.generate
    upsample = ProfileConditionedQwen3RegenLM.upsample
    token_states = ProfileConditionedQwen3RegenLM.token_states
    span_bounds = ProfileConditionedQwen3RegenLM.span_bounds
    _attach_upsampling = ProfileConditionedQwen3RegenLM._attach_upsampling

    def __init__(self, upsample_factor=2, slot_token_id=0):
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
        self._attach_upsampling(upsample_factor, slot_token_id)

    def get_output_embeddings(self):
        return self.unembedding

    def forward_backbone(
        self,
        input_ids,
        attention_mask,
        encoder_input_ids=None,
        encoder_attention_mask=None,
        profile_code=None,
    ):
        if profile_code is None:
            profile_code = self.encoder(encoder_input_ids, encoder_attention_mask)
        ids, mask = self.upsample(input_ids, attention_mask)
        self.seen_backbone_inputs.append((ids.detach().clone(), mask.detach().clone()))
        hidden = self.embedding(ids) + self.projector(profile_code)
        context = (hidden * mask.unsqueeze(-1)).sum(1, keepdim=True)
        context = context / mask.sum(1, keepdim=True).unsqueeze(-1)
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
        # A one-token span holding a two-token target, and a two-token span
        # holding a repeated-token target that needs all four positions.
        "edit_spans": [
            [{"source_start": 1, "source_end": 2, "target_ids": [4, 5]}],
            [],
            [{"source_start": 0, "source_end": 2, "target_ids": [6, 6, 5]}],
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
        max_position_embeddings=32,
        tie_word_embeddings=True,
        use_cache=False,
    )


def test_forward_is_one_upsampled_pass_with_joint_losses():
    torch.manual_seed(7)
    model = TinyConditionedModel()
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

    assert isinstance(outputs, RegenLMOutput)
    assert outputs.target_tokens == 5
    assert outputs.copy_logits.shape == batch["input_ids"].shape
    assert outputs.counts.sum() == 11  # Padding excluded; no-edit row retained.
    assert len(model.seen_backbone_inputs) == 1

    ids, mask = model.seen_backbone_inputs[0]
    # Every token is followed by one PAD slot; batch padding stays invisible.
    assert ids[0].tolist() == [0, 0, 0, 0, 1, 0, 2, 0, 3, 0]
    assert mask[0].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert ids[1].tolist() == [1, 0, 2, 0, 3, 0, 4, 0, 5, 0]
    assert mask[1].all()

    # Both gate losses reach the gate, and the checkpointed CTC branch reaches
    # the adapters through the frozen vocabulary head.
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


def test_span_bounds_follow_the_padding_offset_and_the_factor():
    model = TinyConditionedModel(upsample_factor=3)
    mask = torch.tensor([0, 0, 1, 1, 1])
    assert model.span_bounds(mask, 1, 2) == (9, 12)
    assert model.span_bounds(mask, 0, 3) == (6, 15)
    with pytest.raises(ValueError, match="in bounds"):
        model.span_bounds(mask, 2, 4)
    with pytest.raises(ValueError, match="in bounds"):
        model.span_bounds(mask, 1, 1)


def test_forward_handles_entirely_negative_batch_with_a_graph_connected_zero():
    torch.manual_seed(8)
    model = TinyConditionedModel()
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


def test_forward_without_labels_returns_only_gate_logits():
    model = TinyConditionedModel()
    batch = _tiny_batch()
    del batch["labels"]
    del batch["edit_spans"]
    outputs = model(**batch)
    assert set(outputs) == {"copy_logits"}
    assert outputs["copy_logits"].shape == batch["input_ids"].shape


def test_labels_without_spans_are_rejected():
    model = TinyConditionedModel()
    batch = _tiny_batch()
    del batch["edit_spans"]
    with pytest.raises(ValueError, match="edit_spans"):
        model(**batch)


def test_target_beyond_the_factor_raises_instead_of_silently_zeroing():
    model = TinyConditionedModel(upsample_factor=1)
    batch = _tiny_batch()
    with pytest.raises(ValueError, match="CTC target needs"):
        model(**batch)


def test_generate_splices_ctc_decoded_spans_into_copied_source():
    torch.manual_seed(9)
    model = TinyConditionedModel().eval()
    batch = _tiny_batch()
    inputs = {k: v for k, v in batch.items() if k not in {"labels", "edit_spans"}}

    nothing = model.generate(**inputs, copy_threshold=0.0)
    assert isinstance(nothing, RegenLMGenerationOutput)
    assert not nothing.edit_mask.any()
    assert nothing.sequences == [[1, 2, 3], [1, 2, 3, 4, 5], [7, 8, 9]]

    everything = model.generate(**inputs, copy_threshold=1.0)
    assert torch.equal(everything.edit_mask, batch["attention_mask"].bool())
    assert len(model.seen_backbone_inputs) == 2
    unembedding = model.get_output_embeddings()
    hidden = model.forward_backbone(**inputs)
    for row, sequence in enumerate(everything.sequences):
        low, high = model.span_bounds(
            batch["attention_mask"][row], 0, int(batch["attention_mask"][row].sum())
        )
        predicted = unembedding(hidden[row, low:high]).argmax(-1).tolist()
        assert sequence == collapse_ctc(predicted, 0)
        assert all(token != 0 for token in sequence)


@pytest.mark.parametrize(
    "factor, slot_token_id, message",
    [
        (0, 0, "positive integer"),
        (True, 0, "positive integer"),
        (2, None, "needs a slot token"),
        (2, 11, "existing output-vocabulary token"),
    ],
)
def test_upsampling_settings_reject_impossible_contracts(factor, slot_token_id, message):
    with pytest.raises(ValueError, match=message):
        TinyConditionedModel(upsample_factor=factor, slot_token_id=slot_token_id)


def test_ctc_repeat_blank_and_variable_length_gradients():
    assert collapse_ctc([0, 1, 1, 0, 1, 2, 2, 0], 0) == [1, 1, 2]
    assert contiguous_spans([False, True, True, False, True]) == [(1, 3), (4, 5)]
    projection = torch.nn.Linear(5, 7, bias=False).requires_grad_(False)
    hidden = torch.randn(2, 8, 5, requires_grad=True)
    loss = span_ctc_loss(hidden, [(0, 0, 8, [1, 1, 2])], projection, 0)
    loss.backward()
    assert torch.isfinite(loss)
    assert hidden.grad[0, :8].abs().sum() > 0
    assert hidden.grad[1].abs().sum() == 0
    assert projection.weight.grad is None
    with pytest.raises(ValueError, match="needs 4 slots"):
        span_ctc_loss(hidden, [(0, 0, 3, [1, 1, 2])], projection, 0)
    with pytest.raises(ValueError, match="blank must not occur"):
        span_ctc_loss(hidden, [(0, 0, 8, [1, 0])], projection, 0)
    with pytest.raises(ValueError, match="at least one span"):
        span_ctc_loss(hidden, [], projection, 0)


def test_batched_ctc_matches_per_span_full_vocabulary_ctc():
    """The reduced alphabet and the shared dynamic program change no value."""
    torch.manual_seed(3)
    projection = torch.nn.Linear(5, 11, bias=False).requires_grad_(False)
    hidden = torch.randn(3, 12, 5, dtype=torch.float64, requires_grad=True)
    projection.double()
    spans = [(0, 0, 6, [1, 1, 2]), (2, 4, 12, [3, 4, 5, 6]), (1, 2, 5, [7])]

    batched = span_ctc_loss(hidden, spans, projection, 0)
    reference = hidden.new_zeros(())
    for row, start, end, target in spans:
        logits = projection(hidden[row, start:end])
        reference = reference + torch.nn.functional.ctc_loss(
            logits.log_softmax(-1).unsqueeze(1),
            torch.tensor(target),
            [end - start],
            [len(target)],
            blank=0,
            reduction="sum",
            zero_infinity=False,
        )
    assert torch.allclose(batched, reference, atol=1e-10)

    batched.backward()
    batched_grad = hidden.grad.clone()
    hidden.grad = None
    reference.backward()
    assert torch.allclose(batched_grad, hidden.grad, atol=1e-10)


def test_real_backbone_upsamples_and_exposes_token_states():
    torch.manual_seed(5)
    model = ProfileConditionedQwen3RegenLM(_qwen_config()).eval()

    class Encoder(torch.nn.Module):
        output_dim = 4
        output_slots = 1

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            return input_ids.float().mean(dim=1, keepdim=True).repeat(1, 4).unsqueeze(1)

    model.encoder = Encoder()
    model.projector = torch.nn.Linear(4, 8, bias=False)
    model.trainable_components = ("copy_gate",)
    model.copy_token_id = 31
    model._attach_upsampling(2, 0)

    story = torch.tensor([[0, 2, 3, 4]])
    mask = torch.tensor([[0, 1, 1, 1]])
    hidden = model.forward_backbone(
        input_ids=story, attention_mask=mask, encoder_input_ids=torch.tensor([[1, 2, 3, 4]])
    )
    assert hidden.shape == (1, 8, 8)
    assert model.token_states(hidden).shape == (1, 4, 8)

    outputs = model(
        input_ids=story,
        attention_mask=mask,
        encoder_input_ids=torch.tensor([[1, 2, 3, 4]]),
        labels=torch.tensor([[-100, 31, 3, 31]]),
        edit_spans=[[{"source_start": 1, "source_end": 2, "target_ids": [5, 6]}]],
    )
    assert isinstance(outputs, RegenLMOutput)
    assert outputs.target_tokens == 2
    assert torch.isfinite(outputs.token_loss)
    assert (model.upsample_factor, model.slot_token_id) == (2, 0)
