"""Gate masks and the gate/CTC losses of the single-pass ReGen objective."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.edit_regen.data.natural import ctc_minimum_length

LABEL_IGNORE_INDEX = -100


def label_masks(
    labels: Tensor,
    attention_mask: Tensor | None,
    vocab_size: int,
    copy_token_id: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return valid copy and edit masks for a padded label batch."""
    if labels.ndim != 2:
        raise ValueError("Expected labels shaped [B, T].")
    if attention_mask is not None and attention_mask.shape != labels.shape:
        raise ValueError("The attention mask and labels must have matching shapes.")

    valid_mask = labels.ne(LABEL_IGNORE_INDEX)
    if attention_mask is not None:
        valid_mask &= attention_mask.to(dtype=bool)

    if copy_token_id is None:
        copy_mask = labels.ge(vocab_size)
    else:
        copy_mask = labels.eq(copy_token_id)
    copy_mask &= valid_mask

    edit_mask = labels.ge(0) & labels.lt(vocab_size)
    if copy_token_id is not None:
        edit_mask &= labels.ne(copy_token_id)
    edit_mask &= valid_mask
    return copy_mask, edit_mask


def masked_gate_loss(
    copy_logits: Tensor,
    mask: Tensor | None,
    target: float,
) -> Tensor:
    """Compute gate BCE for one target class, or a graph-connected zero."""
    if mask is None or not mask.any():
        return copy_logits.sum() * 0.0

    selected_logits = copy_logits.squeeze(-1)[mask]
    targets = selected_logits.new_full(selected_logits.shape, target)
    return F.binary_cross_entropy_with_logits(selected_logits, targets)


def span_ctc_loss(
    hidden: Tensor,
    spans: Sequence[tuple[int, int, int, Sequence[int]]],
    expand,
    unembedding,
    blank_token_id: int,
    frames_per_token: int,
    chunk_positions: int = 256,
) -> Tensor:
    """Summed CTC over every span of a batch, in one dynamic program.

    ``spans`` are ``(row, start, end, target)`` with the bounds in *padded
    source-token* positions. A span's CTC frames are not sequence positions:
    ``expand`` turns each of its ``end - start`` token states into
    ``frames_per_token`` consecutive frames, so the backbone never carries a
    position whose only purpose is to be decoded from. Capacity is therefore
    ``frames_per_token`` per source token, as it was when the frames were
    interleaved PAD slots, and the caches are keyed on exactly that bound.

    Two things keep this off the critical path. Every span's states are
    gathered into one flat tensor, so the expansion, the vocabulary projection
    and the CTC recursion each run once for the batch instead of once per span.
    And each row is reduced to the classes the batch's targets name, the blank,
    and one trailing class holding the rest of the vocabulary's mass -- which
    keeps the float32 tensor at ``[frames, alphabet]`` and changes neither the
    loss nor its gradient.

    Expansion and projection are checkpointed together, one chunk at a time, so
    the transient ``[frames, vocabulary]`` tensor is bounded by
    ``chunk_positions`` frames rather than by how many the batch holds.
    Checkpointing the whole loss instead would keep one such tensor per chunk
    alive through the recompute, which grows with span count and so with
    document length.

    The log probabilities are accumulated in at least float32, whatever the
    autocast dtype. Capacity and blank violations raise, rather than silently
    zeroing a span.
    """
    if not spans:
        raise ValueError("span_ctc_loss needs at least one span")
    if frames_per_token < 1:
        raise ValueError("frames_per_token must be positive")
    targets = [[int(token) for token in target] for *_, target in spans]
    token_counts = [end - start for _, start, end, _ in spans]
    frame_counts = [count * frames_per_token for count in token_counts]
    for target, capacity in zip(targets, frame_counts, strict=True):
        if not target or ctc_minimum_length(target) > capacity:
            raise ValueError(
                f"CTC target needs {ctc_minimum_length(target)} frames, got {capacity}"
            )
        if blank_token_id in target:
            raise ValueError("The CTC blank must not occur in a replacement target")

    device = hidden.device
    rows = torch.tensor(
        [row for (row, _, _, _), count in zip(spans, token_counts, strict=True)
         for _ in range(count)],
        dtype=torch.long, device=device,
    )
    columns = torch.tensor(
        [position for _, start, end, _ in spans for position in range(start, end)],
        dtype=torch.long, device=device,
    )

    alphabet = sorted({token for target in targets for token in target} | {blank_token_id})
    blank = alphabet.index(blank_token_id)
    classes = torch.tensor(alphabet, dtype=torch.long, device=device)
    reduced = {token: index for index, token in enumerate(alphabet)}

    # The recursion never reads the trailing class, but folding the rest of the
    # vocabulary into it keeps every row a distribution. That is load bearing:
    # the gradient PyTorch returns for CTC is in logit space and sums to zero
    # over the classes it was given, so dropping the remaining mass would leave
    # the loss right and the gradient quietly wrong. It is read as
    # ``log1p(-kept)`` rather than by masking, which would double the transient.
    accumulate = torch.promote_types(hidden.dtype, torch.float32)
    ceiling = 1.0 - torch.finfo(accumulate).eps

    def project(states: Tensor) -> Tensor:
        logits = unembedding(expand(states)).to(accumulate)
        kept = logits.index_select(-1, classes) - logits.logsumexp(-1, keepdim=True)
        rest = torch.log1p(-kept.logsumexp(-1, keepdim=True).exp().clamp(max=ceiling))
        return torch.cat((kept, rest), dim=-1)

    # Chunk the source states, so the transient the checkpoint bounds is the
    # expanded one: ``chunk_positions`` frames, not that many times the factor.
    stride = max(1, chunk_positions // frames_per_token)
    log_probs = torch.cat(
        [
            checkpoint(project, states, use_reentrant=False)
            for states in hidden[rows, columns].split(stride)
        ]
    )

    frames = max(frame_counts)
    length = max(len(target) for target in targets)
    destination = torch.tensor(
        [index * frames + frame
         for index, count in enumerate(frame_counts) for frame in range(count)],
        dtype=torch.long, device=device,
    )
    padded = log_probs.new_zeros(len(spans) * frames, log_probs.shape[-1]).index_copy(
        0, destination, log_probs
    )
    return F.ctc_loss(
        padded.view(len(spans), frames, log_probs.shape[-1]).transpose(0, 1),
        torch.tensor(
            [[reduced[token] for token in target] + [0] * (length - len(target))
             for target in targets],
            dtype=torch.long, device=device,
        ),
        torch.tensor(frame_counts, dtype=torch.long),
        torch.tensor([len(target) for target in targets], dtype=torch.long),
        blank=blank,
        reduction="sum",
        zero_infinity=False,
    )
