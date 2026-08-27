"""Target preparation and loss helpers for ReGen models."""

from __future__ import annotations

from typing import NamedTuple

from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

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


def compact_edit_tokens(
    hidden_states: Tensor,
    labels: Tensor,
    attention_mask: Tensor | None,
    vocab_size: int,
    copy_token_id: int | None = None,
    edit_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Remove copy/padding positions, drop empty rows, and pad edit targets."""
    if hidden_states.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            "Expected hidden states shaped [B, T, H] and labels shaped [B, T]."
        )
    if hidden_states.shape[:2] != labels.shape:
        raise ValueError(
            "Hidden states and labels must have matching batch and sequence "
            "dimensions."
        )
    if edit_mask is None:
        _, edit_mask = label_masks(
            labels=labels,
            attention_mask=attention_mask,
            vocab_size=vocab_size,
            copy_token_id=copy_token_id,
        )
    elif edit_mask.shape != labels.shape:
        raise ValueError("The edit mask and labels must have matching shapes.")

    compact_hidden_states = []
    compact_labels = []
    for sequence_hidden_states, sequence_labels, sequence_mask in zip(
        hidden_states, labels, edit_mask
    ):
        selected_hidden_states = sequence_hidden_states[sequence_mask]
        if selected_hidden_states.shape[0] == 0:
            continue
        compact_hidden_states.append(selected_hidden_states)
        compact_labels.append(sequence_labels[sequence_mask])

    if not compact_hidden_states:
        hidden_size = hidden_states.shape[-1]
        return (
            hidden_states.new_zeros((0, 0, hidden_size)),
            labels.new_full((0, 0), LABEL_IGNORE_INDEX),
        )

    return (
        pad_sequence(compact_hidden_states, batch_first=True, padding_value=0.0),
        pad_sequence(
            compact_labels,
            batch_first=True,
            padding_value=LABEL_IGNORE_INDEX,
        ),
    )


class RegenLossInputs(NamedTuple):
    """Masks and compact edit targets consumed by ReGen objectives."""

    token_hidden_states: Tensor
    token_labels: Tensor | None
    copy_mask: Tensor | None
    edit_mask: Tensor | None


def prepare_loss_inputs(
    hidden_states: Tensor,
    labels: Tensor | None,
    attention_mask: Tensor | None,
    vocab_size: int,
    copy_token_id: int | None,
) -> RegenLossInputs:
    """Prepare masks and compact token targets for the three losses."""
    if labels is None:
        return RegenLossInputs(hidden_states, None, None, None)

    copy_mask, edit_mask = label_masks(
        labels=labels,
        attention_mask=attention_mask,
        vocab_size=vocab_size,
        copy_token_id=copy_token_id,
    )
    token_hidden_states, token_labels = compact_edit_tokens(
        hidden_states=hidden_states,
        labels=labels,
        attention_mask=attention_mask,
        vocab_size=vocab_size,
        copy_token_id=copy_token_id,
        edit_mask=edit_mask,
    )
    return RegenLossInputs(
        token_hidden_states=token_hidden_states,
        token_labels=token_labels,
        copy_mask=copy_mask,
        edit_mask=edit_mask,
    )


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


def token_cross_entropy(logits: Tensor, labels: Tensor | None) -> Tensor:
    """Compute vocabulary CE, or a graph-connected zero without targets."""
    if labels is None or labels.numel() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=LABEL_IGNORE_INDEX,
    )
