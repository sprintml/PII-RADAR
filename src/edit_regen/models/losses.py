"""Target preparation and loss helpers for ReGen models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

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


def span_ce_loss(
    hidden: Tensor,
    target: Sequence[int],
    unembedding,
    stop_token_id: int,
) -> Tensor:
    """Ordinary token CE on target + stop; unsupervised later slots ignored."""
    if not target or len(target) + 1 > hidden.shape[0]:
        raise ValueError(
            f"CE target plus stop needs {len(target) + 1} slots, got {hidden.shape[0]}"
        )
    if stop_token_id in target:
        raise ValueError("The CE stop token must not occur in a replacement target")
    labels = torch.tensor(
        [*target, int(stop_token_id)], dtype=torch.long, device=hidden.device
    )
    logits = unembedding(hidden[: len(labels)]).float()
    return F.cross_entropy(logits, labels, reduction="sum")


def span_ctc_loss(
    hidden: Tensor,
    target: Sequence[int],
    unembedding,
    blank_token_id: int,
) -> Tensor:
    """Float32 CTC, with explicit capacity errors instead of zeroed examples."""
    if not target or ctc_minimum_length(target) > hidden.shape[0]:
        raise ValueError(
            f"CTC target needs {ctc_minimum_length(target)} slots, "
            f"got {hidden.shape[0]}"
        )
    if blank_token_id in target:
        raise ValueError("The CTC blank must not occur in a replacement target")
    logits = unembedding(hidden).float()
    targets = torch.tensor(target, dtype=torch.long, device=hidden.device)
    log_probs = logits.log_softmax(-1).unsqueeze(1)
    # Native implementation supports the existing (nonzero) vocabulary blank.
    return F.ctc_loss(
        log_probs,
        targets,
        [hidden.shape[0]],
        [len(target)],
        blank=int(blank_token_id),
        reduction="sum",
        zero_infinity=False,
    )


def token_cross_entropy(logits: Tensor, labels: Tensor | None) -> Tensor:
    """Compute vocabulary CE, or a graph-connected zero without targets."""
    if labels is None or labels.numel() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=LABEL_IGNORE_INDEX,
    )


def field_balanced_replacement_loss(
    *,
    logits: Tensor,
    labels: Tensor,
    attention_mask: Tensor,
    field_ids: Tensor,
    copy_token_id: int,
    field_count: int,
) -> Tensor:
    """Average replacement-token CE within fields, then across stories.

    ``logits`` use the compact edit-token layout returned by
    :func:`prepare_loss_inputs`, while ``labels`` and ``field_ids`` retain the
    full padded story layout.  Each story therefore contributes equally, and
    each replacement field present in that story contributes equally within
    it, regardless of its number of tokens.
    """
    if field_ids.shape != labels.shape:
        raise ValueError("Replacement field IDs must align with story labels")
    _, edit_mask = label_masks(
        labels,
        attention_mask,
        logits.shape[-1],
        copy_token_id,
    )
    editable_rows = edit_mask.any(dim=1)
    if int(editable_rows.sum()) != logits.shape[0]:
        raise ValueError("Compacted logits do not match editable story rows")

    profile_losses = []
    compact_row = 0
    for row in range(labels.shape[0]):
        if not editable_rows[row]:
            continue
        row_labels = labels[row][edit_mask[row]]
        row_fields = field_ids[row][edit_mask[row]]
        row_logits = logits[compact_row, : row_labels.numel()].float()
        compact_row += 1
        if row_fields.lt(0).any() or row_fields.ge(int(field_count)).any():
            raise ValueError("Every edit token must have one valid field ID")
        token_losses = F.cross_entropy(row_logits, row_labels, reduction="none")
        present = row_fields.unique(sorted=True)
        field_losses = [token_losses[row_fields.eq(field)].mean() for field in present]
        profile_losses.append(torch.stack(field_losses).mean())
    if not profile_losses:
        return logits.sum() * 0.0
    return torch.stack(profile_losses).mean()
