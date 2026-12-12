"""The span losses and readers: batched CTC and left-to-right CE against per-span references."""

import pytest
import torch

from src.edit_regen.models.losses import label_masks, span_ctc_loss, span_left_to_right_ce_loss
from src.edit_regen.models.objectives import collapse_ctc, contiguous_spans, read_left_to_right


def test_ctc_collapses_repeats_and_blanks_and_checks_its_inputs():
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


@pytest.mark.parametrize("frames_per_token", [1, 2, 3])
def test_left_to_right_ce_matches_per_frame_cross_entropy(frames_per_token):
    """Target, then the stop, then nothing: and no frame counted twice or missed.

    The reference expands every frame of every span and labels it by hand, so
    this pins the frame order, the stop, the unsupervised tail, a target that
    fills its span (no stop), and that projecting only the labeled frames, in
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


def test_label_masks_separate_copy_and_edit():
    labels = torch.tensor([[10, 2, -100]])
    copy_mask, edit_mask = label_masks(labels, None, vocab_size=4, copy_token_id=10)
    assert copy_mask.tolist() == [[True, False, False]]
    assert edit_mask.tolist() == [[False, True, False]]
