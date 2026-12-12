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

from src.edit_regen.models.regen import RegenLMGenerationOutput, RegenLMOutput
from src.edit_regen.models.objectives import (
    REPLACEMENT_OBJECTIVES,
    collapse_ctc,
    read_left_to_right,
)
from tests.support.regen import TinyRegenModel, model_inputs, tiny_batch, without_edits


def whole_row_frames(model, batch, hidden, row):
    """The frames a span covering all of `row`'s real tokens expands into, and its width."""
    low, high = model.span_bounds(
        batch["attention_mask"][row], 0, int(batch["attention_mask"][row].sum())
    )
    return model.expand_frames(hidden[row, low:high]), high - low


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
    batch = tiny_batch()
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
    batch = tiny_batch()
    batch = without_edits(batch)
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
    batch = tiny_batch()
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
    batch = tiny_batch()
    del batch["labels"]
    del batch["edit_spans"]
    outputs = model(**batch)
    assert set(outputs) == {"copy_logits"}
    assert outputs["copy_logits"].shape == batch["input_ids"].shape


def test_labels_without_spans_are_rejected():
    model = TinyRegenModel()
    batch = tiny_batch()
    del batch["edit_spans"]
    with pytest.raises(ValueError, match="edit_spans"):
        model(**batch)


def test_target_beyond_the_factor_raises_instead_of_silently_zeroing():
    model = TinyRegenModel(upsample_factor=1)
    batch = tiny_batch()
    with pytest.raises(ValueError, match="CTC target needs"):
        model(**batch)


def test_generate_splices_ctc_decoded_spans_into_copied_source():
    torch.manual_seed(9)
    model = TinyRegenModel().eval()
    batch = tiny_batch()
    inputs = model_inputs(batch)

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
        frames, width = whole_row_frames(model, batch, hidden, row)
        # A whole-row span expands to factor frames per token, so a rewritten
        # row may come back up to that many times longer.
        assert frames.shape[0] == width * model.upsample_factor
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


def test_left_to_right_objective_trains_and_decodes_through_the_same_heads():
    """Same pass, same frames; only the loss and the reading change."""
    torch.manual_seed(12)
    model = TinyRegenModel(replacement_objective="left_to_right_ce")
    assert model.objective is REPLACEMENT_OBJECTIVES["left_to_right_ce"]
    assert model.objective.checkpoint_name != REPLACEMENT_OBJECTIVES["ctc"].checkpoint_name
    assert model.objective.log_name == "ce_loss"
    batch = tiny_batch()
    outputs = model(**batch)
    assert outputs.target_tokens == 5
    assert torch.isfinite(outputs.token_loss) and outputs.token_loss > 0
    gradients = torch.autograd.grad(
        outputs.token_loss, (model.lora_A, model.frame_expand.weight)
    )
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)

    model.eval()
    inputs = model_inputs(batch)
    everything = model.generate(**inputs, copy_threshold=1.0)
    hidden = model.forward_backbone(**inputs)
    for row, sequence in enumerate(everything.sequences):
        frames, _ = whole_row_frames(model, batch, hidden, row)
        predicted = model.get_output_embeddings()(frames).argmax(-1).tolist()
        assert sequence == read_left_to_right(predicted, 0)


def test_unknown_replacement_objective_is_refused():
    with pytest.raises(ValueError, match="replacement_objective must be one of"):
        TinyRegenModel(replacement_objective="mse")
