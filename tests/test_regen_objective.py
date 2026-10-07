"""Single-pass ReGen: one position per token, gate on the tokens, CTC on the spans.

The document is read by one backbone pass at its own length. The copy gate
scores each token's state; a span's replacement is CTC-decoded from the
``upsample_factor`` frames each of its token states expands into, so a target
may be up to ``upsample_factor`` times the span length. The frames are made by
``frame_expand`` rather than carried as PAD positions, which is what keeps the
backbone off a doubled sequence. PAD is the CTC blank.
"""

import pytest
import torch
from transformers import Qwen3Config

from src.edit_regen.models.losses import span_ctc_loss, span_left_to_right_ce_loss
from src.edit_regen.models.regen import (
    REPLACEMENT_OBJECTIVES,
    NonConditionedQwen3RegenLM,
    Qwen3RegenLM,
    RegenLMGenerationOutput,
    RegenLMOutput,
    collapse_ctc,
    contiguous_spans,
    read_left_to_right,
)


class TinyRegenModel(torch.nn.Module):
    """Small differentiable backbone with the same frozen/trainable boundary.

    It borrows the production objective methods verbatim, so these tests
    exercise the shipped code rather than a copy of it, without paying for a
    real 152k-row vocabulary projection.
    """

    copy_token_id = 10

    forward = Qwen3RegenLM.forward
    scored_mask = Qwen3RegenLM.scored_mask
    replacement_loss = Qwen3RegenLM.replacement_loss
    generate = Qwen3RegenLM.generate
    expand_frames = Qwen3RegenLM.expand_frames
    objective = Qwen3RegenLM.objective
    decode_frames = Qwen3RegenLM.decode_frames
    span_bounds = Qwen3RegenLM.span_bounds
    _attach_frame_expansion = Qwen3RegenLM._attach_frame_expansion

    def __init__(self, upsample_factor=2, slot_token_id=0, replacement_objective="ctc"):
        super().__init__()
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
        # Attached last, as in the real model: frame_expand is a trained head,
        # so it stays outside the frozen set.
        self._attach_frame_expansion(upsample_factor, slot_token_id, replacement_objective)

    def get_output_embeddings(self):
        return self.unembedding

    def forward_backbone(self, input_ids=None, attention_mask=None, **kwargs):
        del kwargs
        ids = input_ids
        mask = torch.ones_like(ids) if attention_mask is None else attention_mask
        self.seen_backbone_inputs.append((ids.detach().clone(), mask.detach().clone()))
        hidden = self.embedding(ids)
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


def test_forward_is_one_unexpanded_pass_with_joint_losses():
    torch.manual_seed(7)
    model = TinyRegenModel()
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
    # The backbone reads the document at its own length: no interleaved slots,
    # which is the whole point of expanding at the head instead.
    assert torch.equal(ids, batch["input_ids"])
    assert torch.equal(mask, batch["attention_mask"])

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
        outputs.token_loss,
        (model.lora_A, model.lora_B, model.frame_expand.weight),
        retain_graph=True,
    )
    assert all(
        torch.isfinite(g).all() and g.abs().sum() > 0 for g in span_gradients
    )
    # Each frame of a token gets its own gradient, or the expansion could never
    # learn to emit more than one token per source token.
    first, second = span_gradients[2].chunk(2, dim=0)
    assert not torch.allclose(first, second)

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


def test_span_bounds_follow_the_padding_offset_only():
    """Bounds are sequence positions now; the factor lives in the expansion."""
    model = TinyRegenModel(upsample_factor=3)
    mask = torch.tensor([0, 0, 1, 1, 1])
    assert model.span_bounds(mask, 1, 2) == (3, 4)
    assert model.span_bounds(mask, 0, 3) == (2, 5)
    with pytest.raises(ValueError, match="in bounds"):
        model.span_bounds(mask, 2, 4)
    with pytest.raises(ValueError, match="in bounds"):
        model.span_bounds(mask, 1, 1)


def test_forward_handles_entirely_negative_batch_with_a_graph_connected_zero():
    torch.manual_seed(8)
    model = TinyRegenModel()
    batch = _tiny_batch()
    batch["labels"] = torch.where(batch["attention_mask"].bool(), 10, -100)
    batch["edit_spans"] = [[], [], []]
    outputs = model(**batch)

    assert outputs.token_loss.item() == outputs.edit_loss.item() == 0
    assert outputs.target_tokens == 0
    assert len(model.seen_backbone_inputs) == 1
    # A graph-connected zero keeps every rank's backward collective aligned,
    # and it has to reach frame_expand too -- nothing else does when a
    # microbatch has no span, and DDP wants a gradient for every trained
    # parameter on every rank.
    (outputs.copy_loss + outputs.edit_loss + outputs.token_loss).backward()
    assert model.copy_gate.weight.grad.abs().sum() > 0
    assert model.frame_expand.weight.grad is not None
    assert model.frame_expand.weight.grad.abs().sum() == 0


def test_detection_only_forward_skips_the_frames_entirely():
    """The detection stage: the gate is trained and no span is ever expanded."""
    torch.manual_seed(11)
    model = TinyRegenModel()
    # The detection trainable group: frame_expand stays at its identities.
    model.frame_expand.requires_grad_(False)
    batch = _tiny_batch()
    outputs = model(**batch, compute_replacement_loss=False)

    assert outputs.token_loss.item() == 0.0
    assert outputs.target_tokens == 0
    (outputs.copy_loss + outputs.edit_loss + outputs.token_loss).backward()
    assert model.copy_gate.weight.grad.abs().sum() > 0
    assert model.lora_A.grad.abs().sum() > 0
    # Not merely zero: the CTC dynamic program was never run.
    assert model.frame_expand.weight.grad is None


def test_forward_without_labels_returns_only_gate_logits():
    model = TinyRegenModel()
    batch = _tiny_batch()
    del batch["labels"]
    del batch["edit_spans"]
    outputs = model(**batch)
    assert set(outputs) == {"copy_logits"}
    assert outputs["copy_logits"].shape == batch["input_ids"].shape


def test_labels_without_spans_are_rejected():
    model = TinyRegenModel()
    batch = _tiny_batch()
    del batch["edit_spans"]
    with pytest.raises(ValueError, match="edit_spans"):
        model(**batch)


def test_target_beyond_the_factor_raises_instead_of_silently_zeroing():
    model = TinyRegenModel(upsample_factor=1)
    batch = _tiny_batch()
    with pytest.raises(ValueError, match="CTC target needs"):
        model(**batch)


def test_generate_splices_ctc_decoded_spans_into_copied_source():
    torch.manual_seed(9)
    model = TinyRegenModel().eval()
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
        frames = model.expand_frames(hidden[row, low:high])
        # A whole-row span expands to factor frames per token, so a rewritten
        # row may come back up to that many times longer.
        assert frames.shape[0] == (high - low) * model.upsample_factor
        predicted = unembedding(frames).argmax(-1).tolist()
        assert sequence == collapse_ctc(predicted, 0)
        assert all(token != 0 for token in sequence)


@pytest.mark.parametrize(
    "factor, slot_token_id, message",
    [
        (0, 0, "positive integer"),
        (True, 0, "positive integer"),
        (2, None, "needs a blank token"),
        (2, 11, "existing output-vocabulary token"),
    ],
)
def test_expansion_settings_reject_impossible_contracts(factor, slot_token_id, message):
    with pytest.raises(ValueError, match=message):
        TinyRegenModel(upsample_factor=factor, slot_token_id=slot_token_id)


def test_ctc_repeat_blank_and_variable_length_gradients():
    assert collapse_ctc([0, 1, 1, 0, 1, 2, 2, 0], 0) == [1, 1, 2]
    assert contiguous_spans([False, True, True, False, True]) == [(1, 3), (4, 5)]
    projection = torch.nn.Linear(5, 7, bias=False).requires_grad_(False)
    hidden = torch.randn(2, 8, 5, requires_grad=True)
    identity = lambda states: states
    loss = span_ctc_loss(hidden, [(0, 0, 8, [1, 1, 2])], identity, projection, 0, 1)
    loss.backward()
    assert torch.isfinite(loss)
    assert hidden.grad[0, :8].abs().sum() > 0
    assert hidden.grad[1].abs().sum() == 0
    assert projection.weight.grad is None
    with pytest.raises(ValueError, match="needs 4 frames"):
        span_ctc_loss(hidden, [(0, 0, 3, [1, 1, 2])], identity, projection, 0, 1)
    with pytest.raises(ValueError, match="blank must not occur"):
        span_ctc_loss(hidden, [(0, 0, 8, [1, 0])], identity, projection, 0, 1)
    with pytest.raises(ValueError, match="at least one span"):
        span_ctc_loss(hidden, [], identity, projection, 0, 1)
    with pytest.raises(ValueError, match="frames_per_token must be positive"):
        span_ctc_loss(hidden, [(0, 0, 8, [1])], identity, projection, 0, 0)


@pytest.mark.parametrize("frames_per_token", [1, 2, 3])
def test_batched_ctc_matches_per_span_full_vocabulary_ctc(frames_per_token):
    """The reduced alphabet, the shared program and the expansion change no value.

    The reference expands each span itself and runs full-vocabulary CTC over
    the result, so this pins the frame *order* too: a token's frames must stay
    adjacent and in token order, or a span's alignment lattice changes.
    """
    torch.manual_seed(3)
    projection = torch.nn.Linear(5, 11, bias=False).requires_grad_(False).double()
    expansion = torch.nn.Linear(5, frames_per_token * 5, bias=False).requires_grad_(False).double()
    hidden = torch.randn(3, 12, 5, dtype=torch.float64, requires_grad=True)
    expand = lambda states: expansion(states).view(-1, 5)
    spans = [(0, 0, 6, [1, 1, 2]), (2, 4, 12, [3, 4, 5, 6]), (1, 2, 5, [7])]

    batched = span_ctc_loss(hidden, spans, expand, projection, 0, frames_per_token)
    reference = hidden.new_zeros(())
    for row, start, end, target in spans:
        logits = projection(expand(hidden[row, start:end]))
        reference = reference + torch.nn.functional.ctc_loss(
            logits.log_softmax(-1).unsqueeze(1),
            torch.tensor(target),
            [(end - start) * frames_per_token],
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


def test_real_backbone_reads_one_position_per_token():
    torch.manual_seed(5)
    model = NonConditionedQwen3RegenLM(_qwen_config()).eval()
    model.trainable_components = ("copy_gate",)
    model.copy_token_id = 31
    model._attach_frame_expansion(2, 0)

    story = torch.tensor([[0, 2, 3, 4]])
    mask = torch.tensor([[0, 1, 1, 1]])
    hidden = model.forward_backbone(input_ids=story, attention_mask=mask)
    # One state per source token, and each expands into upsample_factor frames.
    assert hidden.shape == (1, 4, 8)
    assert model.expand_frames(hidden[0, 1:3]).shape == (4, 8)

    outputs = model(
        input_ids=story,
        attention_mask=mask,
        labels=torch.tensor([[-100, 31, 3, 31]]),
        edit_spans=[[{"source_start": 1, "source_end": 2, "target_ids": [5, 6]}]],
    )
    assert isinstance(outputs, RegenLMOutput)
    assert outputs.target_tokens == 2
    assert torch.isfinite(outputs.token_loss)
    assert (model.upsample_factor, model.slot_token_id) == (2, 0)


@pytest.mark.parametrize("frames_per_token", [1, 2, 3])
def test_left_to_right_ce_matches_per_frame_cross_entropy(frames_per_token):
    """Target, then the stop, then nothing: and no frame counted twice or missed.

    The reference expands every frame of every span and labels it by hand, so
    this pins the frame order, the stop, the unsupervised tail, a target that
    fills its span (no stop), and that projecting only the labelled frames, in
    any chunking, changes neither the value nor the gradient.
    """
    torch.manual_seed(4)
    projection = torch.nn.Linear(5, 11, bias=False).requires_grad_(False).double()
    expansion = torch.nn.Linear(5, frames_per_token * 5, bias=False).requires_grad_(False).double()
    hidden = torch.randn(3, 12, 5, dtype=torch.float64, requires_grad=True)
    expand = lambda states: expansion(states).view(-1, 5)
    spans = [
        (0, 0, 6, [1, 1, 2]),
        (2, 4, 12, [3, 4, 5, 6]),
        (1, 2, 5, list(range(1, 1 + 3 * frames_per_token))),
    ]

    reference = hidden.new_zeros(())
    for row, start, end, target in spans:
        logits = projection(expand(hidden[row, start:end]))
        labels = torch.full((logits.shape[0],), -100)
        labels[: len(target)] = torch.tensor(target)
        if len(target) < logits.shape[0]:
            labels[len(target)] = 0
        reference = reference + torch.nn.functional.cross_entropy(
            logits, labels, reduction="sum"
        )
    reference.backward()
    reference_grad = hidden.grad.clone()

    for chunk_positions in (256, frames_per_token):
        hidden.grad = None
        batched = span_left_to_right_ce_loss(
            hidden, spans, expand, projection, 0, frames_per_token,
            chunk_positions=chunk_positions,
        )
        assert torch.allclose(batched, reference, atol=1e-10)
        batched.backward()
        assert torch.allclose(hidden.grad, reference_grad, atol=1e-10)
    # The frames after the stop are never read: tokens past the first span's
    # stop receive no gradient at all.
    stop_tokens = -(-4 // frames_per_token)
    assert hidden.grad[0, stop_tokens:6].abs().sum() == 0


def test_left_to_right_ce_refuses_impossible_targets_and_reads_up_to_the_stop():
    assert read_left_to_right([3, 3, 4, 0, 5, 0], 0) == [3, 3, 4]
    assert read_left_to_right([3, 4], 0) == [3, 4]
    assert read_left_to_right([0, 3], 0) == []
    projection = torch.nn.Linear(5, 7, bias=False).requires_grad_(False)
    hidden = torch.randn(1, 4, 5)
    identity = lambda states: states
    # Two frames hold a two-token target with no room for the stop, which is
    # also where CTC needs three for a repeat; three tokens do not fit at all.
    assert torch.isfinite(
        span_left_to_right_ce_loss(hidden, [(0, 0, 2, [1, 1])], identity, projection, 0, 1)
    )
    with pytest.raises(ValueError, match="needs 3 frames, got 2"):
        span_left_to_right_ce_loss(hidden, [(0, 0, 2, [1, 2, 3])], identity, projection, 0, 1)
    with pytest.raises(ValueError, match="stop token must not occur"):
        span_left_to_right_ce_loss(hidden, [(0, 0, 4, [1, 0])], identity, projection, 0, 1)
    with pytest.raises(ValueError, match="at least one span"):
        span_left_to_right_ce_loss(hidden, [], identity, projection, 0, 1)
    with pytest.raises(ValueError, match="frames_per_token must be positive"):
        span_left_to_right_ce_loss(hidden, [(0, 0, 4, [1])], identity, projection, 0, 0)
    with pytest.raises(ValueError, match="replacement_objective must be one of"):
        TinyRegenModel(replacement_objective="mse")


def test_left_to_right_objective_trains_and_decodes_through_the_same_heads():
    """Same pass, same frames; only the loss and the reading change."""
    torch.manual_seed(12)
    model = TinyRegenModel(replacement_objective="left_to_right_ce")
    assert model.objective is REPLACEMENT_OBJECTIVES["left_to_right_ce"]
    assert model.objective.checkpoint_name != REPLACEMENT_OBJECTIVES["ctc"].checkpoint_name
    assert model.objective.log_name == "ce_loss"
    batch = _tiny_batch()
    outputs = model(**batch)
    assert outputs.target_tokens == 5
    assert torch.isfinite(outputs.token_loss) and outputs.token_loss > 0
    gradients = torch.autograd.grad(
        outputs.token_loss, (model.lora_A, model.frame_expand.weight)
    )
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)

    model.eval()
    inputs = {k: v for k, v in batch.items() if k not in {"labels", "edit_spans"}}
    everything = model.generate(**inputs, copy_threshold=1.0)
    hidden = model.forward_backbone(**inputs)
    for row, sequence in enumerate(everything.sequences):
        low, high = model.span_bounds(
            batch["attention_mask"][row], 0, int(batch["attention_mask"][row].sum())
        )
        frames = model.expand_frames(hidden[row, low:high])
        predicted = model.get_output_embeddings()(frames).argmax(-1).tolist()
        assert sequence == read_left_to_right(predicted, 0)
