"""Gate masks and the gate/CTC losses of the single-pass ReGen objective."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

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
