"""Gate masks and the gate, CTC and left-to-right CE losses of the single-pass ReGen objective."""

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


def _check_span_inputs(name: str, spans: Sequence, frames_per_token: int) -> None:
    if not spans:
        raise ValueError(f"{name} needs at least one span")
    if frames_per_token < 1:
        raise ValueError("frames_per_token must be positive")


def gather_span_states(hidden: Tensor, rows: Sequence[int], columns: Sequence[int]) -> Tensor:
    """Gather the token states at ``(rows[i], columns[i])`` into one flat ``[n, width]`` tensor."""
    return hidden[
        torch.tensor(rows, dtype=torch.long, device=hidden.device),
        torch.tensor(columns, dtype=torch.long, device=hidden.device),
    ]


def _chunk_stride(chunk_positions: int, frames_per_token: int) -> int:
    """Source states per chunk, so the transient a checkpoint bounds is the expanded one.

    That is ``chunk_positions`` frames, not that many times the factor.
    """
    return max(1, chunk_positions // frames_per_token)


def _check_ctc_targets(
    targets: Sequence[Sequence[int]], frame_counts: Sequence[int], blank_token_id: int
) -> None:
    for target, capacity in zip(targets, frame_counts, strict=True):
        if not target or ctc_minimum_length(target) > capacity:
            raise ValueError(
                f"CTC target needs {ctc_minimum_length(target)} frames, got {capacity}"
            )
        if blank_token_id in target:
            raise ValueError("The CTC blank must not occur in a replacement target")


def _reduced_log_probs(
    states: Tensor, expand, unembedding, classes: Tensor, stride: int
) -> Tensor:
    """Per-frame log probabilities over ``classes`` plus one class for the rest of the vocabulary.

    The recursion never reads the trailing class, but folding the rest of the
    vocabulary into it keeps every row a distribution. That is load bearing:
    the gradient PyTorch returns for CTC is in logit space and sums to zero
    over the classes it was given, so dropping the remaining mass would leave
    the loss right and the gradient quietly wrong. It is read as
    ``log1p(-kept)`` rather than by masking, which would double the transient.
    """
    accumulate = torch.promote_types(states.dtype, torch.float32)
    ceiling = 1.0 - torch.finfo(accumulate).eps

    def project(chunk: Tensor) -> Tensor:
        logits = unembedding(expand(chunk)).to(accumulate)
        kept = logits.index_select(-1, classes) - logits.logsumexp(-1, keepdim=True)
        rest = torch.log1p(-kept.logsumexp(-1, keepdim=True).exp().clamp(max=ceiling))
        return torch.cat((kept, rest), dim=-1)

    return torch.cat(
        [checkpoint(project, chunk, use_reentrant=False) for chunk in states.split(stride)]
    )


def _padded_frames(log_probs: Tensor, frame_counts: Sequence[int]) -> Tensor:
    """Lay each span's frames out in a row of ``[spans, frames, classes]``, zero padded."""
    frames = max(frame_counts)
    destination = torch.tensor(
        [index * frames + frame
         for index, count in enumerate(frame_counts) for frame in range(count)],
        dtype=torch.long, device=log_probs.device,
    )
    padded = log_probs.new_zeros(len(frame_counts) * frames, log_probs.shape[-1]).index_copy(
        0, destination, log_probs
    )
    return padded.view(len(frame_counts), frames, log_probs.shape[-1])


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
    _check_span_inputs("span_ctc_loss", spans, frames_per_token)
    targets = [[int(token) for token in target] for *_, target in spans]
    token_counts = [end - start for _, start, end, _ in spans]
    frame_counts = [count * frames_per_token for count in token_counts]
    _check_ctc_targets(targets, frame_counts, blank_token_id)

    states = gather_span_states(
        hidden,
        [row for (row, _, _, _), count in zip(spans, token_counts, strict=True)
         for _ in range(count)],
        [position for _, start, end, _ in spans for position in range(start, end)],
    )
    alphabet = sorted({token for target in targets for token in target} | {blank_token_id})
    reduced = {token: index for index, token in enumerate(alphabet)}
    log_probs = _reduced_log_probs(
        states,
        expand,
        unembedding,
        torch.tensor(alphabet, dtype=torch.long, device=hidden.device),
        _chunk_stride(chunk_positions, frames_per_token),
    )
    length = max(len(target) for target in targets)
    return F.ctc_loss(
        _padded_frames(log_probs, frame_counts).transpose(0, 1),
        torch.tensor(
            [[reduced[token] for token in target] + [0] * (length - len(target))
             for target in targets],
            dtype=torch.long, device=hidden.device,
        ),
        torch.tensor(frame_counts, dtype=torch.long),
        torch.tensor([len(target) for target in targets], dtype=torch.long),
        blank=alphabet.index(blank_token_id),
        reduction="sum",
        zero_infinity=False,
    )


def _left_to_right_frames(
    spans: Sequence[tuple[int, int, int, Sequence[int]]],
    stop_token_id: int,
    frames_per_token: int,
) -> tuple[list[int], list[int], list[int]]:
    """The source positions whose frames carry a label, and every one of those frames' label.

    A span contributes its leading tokens, enough to cover its target and the
    stop; frames past the stop are ignored.
    """
    rows: list[int] = []
    columns: list[int] = []
    labels: list[int] = []
    for row, start, end, target in spans:
        target = [int(token) for token in target]
        capacity = (end - start) * frames_per_token
        if not target or len(target) > capacity:
            raise ValueError(
                f"Left-to-right target needs {len(target)} frames, got {capacity}"
            )
        if stop_token_id in target:
            raise ValueError("The stop token must not occur in a replacement target")
        supervised = target if len(target) == capacity else [*target, int(stop_token_id)]
        tokens = -(-len(supervised) // frames_per_token)
        rows.extend([row] * tokens)
        columns.extend(range(start, start + tokens))
        labels.extend(supervised)
        labels.extend([LABEL_IGNORE_INDEX] * (tokens * frames_per_token - len(supervised)))
    return rows, columns, labels


def span_left_to_right_ce_loss(
    hidden: Tensor,
    spans: Sequence[tuple[int, int, int, Sequence[int]]],
    expand,
    unembedding,
    stop_token_id: int,
    frames_per_token: int,
    chunk_positions: int = 256,
) -> Tensor:
    """Summed cross entropy over every span, the replacement written left to right.

    The fixed-alignment ablation of :func:`span_ctc_loss`, over the same spans
    and the same frames. Frame ``j`` of a span is trained towards target token
    ``j``, the frame after the last target token towards PAD -- the stop --
    and every frame after that is unsupervised, so a replacement is read back
    as the frames' argmax up to the first PAD. A target that fills all of its
    span's frames needs no stop, since the span ends where it does. That keeps
    the frames a target needs at its own length, which every span a CTC cache
    admits already satisfies, so the two objectives train on the same rows.

    Only the frames that carry a label are computed: a span's leading tokens
    are expanded until they cover its target and stop, and the rest of the
    span never reaches the vocabulary projection. Each chunk is projected and
    scored inside its own checkpoint, so the ``[frames, vocabulary]`` logits do
    not outlive the chunk. The sum is accumulated in at least float32.
    """
    _check_span_inputs("span_left_to_right_ce_loss", spans, frames_per_token)
    rows, columns, labels = _left_to_right_frames(spans, stop_token_id, frames_per_token)
    targets = torch.tensor(labels, dtype=torch.long, device=hidden.device)
    accumulate = torch.promote_types(hidden.dtype, torch.float32)

    def score(states: Tensor, frame_labels: Tensor) -> Tensor:
        logits = unembedding(expand(states)).to(accumulate)
        return F.cross_entropy(
            logits, frame_labels, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
        )

    stride = _chunk_stride(chunk_positions, frames_per_token)
    total = hidden.new_zeros((), dtype=accumulate)
    for index, chunk in enumerate(gather_span_states(hidden, rows, columns).split(stride)):
        offset = index * stride * frames_per_token
        frame_labels = targets[offset : offset + chunk.shape[0] * frames_per_token]
        total = total + checkpoint(score, chunk, frame_labels, use_reentrant=False)
    return total
