"""Regenerative Qwen3 language-model utilities."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import Qwen3ForCausalLM

_LABEL_IGNORE_INDEX = -100


def _label_masks(
    labels: Tensor,
    attention_mask: Tensor | None,
    vocab_size: int,
    copy_token_id: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return valid copy and non-copy masks for a padded label batch."""
    if labels.ndim != 2:
        raise ValueError("Expected labels shaped [B, T].")
    if attention_mask is not None and attention_mask.shape != labels.shape:
        raise ValueError("The attention mask and labels must have matching shapes.")

    valid_mask = labels.ne(_LABEL_IGNORE_INDEX)
    if attention_mask is not None:
        valid_mask &= attention_mask.to(dtype=bool)

    if copy_token_id is None:
        copy_mask = labels.ge(vocab_size)
    else:
        copy_mask = labels.eq(copy_token_id)
    copy_mask &= valid_mask

    non_copy_mask = labels.ge(0) & labels.lt(vocab_size)
    if copy_token_id is not None:
        non_copy_mask &= labels.ne(copy_token_id)
    non_copy_mask &= valid_mask
    return copy_mask, non_copy_mask


def _compact_non_copy_tokens(
    hidden_states: Tensor,
    labels: Tensor,
    attention_mask: Tensor | None,
    vocab_size: int,
    copy_token_id: int | None = None,
    non_copy_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Remove copy/padding positions, drop empty rows, and pad the result."""
    if hidden_states.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            "Expected hidden states shaped [B, T, H] and labels shaped [B, T]."
        )
    if hidden_states.shape[:2] != labels.shape:
        raise ValueError(
            "Hidden states and labels must have matching batch and sequence "
            "dimensions."
        )
    if non_copy_mask is None:
        _, non_copy_mask = _label_masks(
            labels=labels,
            attention_mask=attention_mask,
            vocab_size=vocab_size,
            copy_token_id=copy_token_id,
        )
    elif non_copy_mask.shape != labels.shape:
        raise ValueError("The non-copy mask and labels must have matching shapes.")

    compact_hidden_states = []
    compact_labels = []
    for sequence_hidden_states, sequence_labels, sequence_mask in zip(
        hidden_states, labels, non_copy_mask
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
            labels.new_full((0, 0), _LABEL_IGNORE_INDEX),
        )

    return (
        pad_sequence(compact_hidden_states, batch_first=True, padding_value=0.0),
        pad_sequence(
            compact_labels,
            batch_first=True,
            padding_value=_LABEL_IGNORE_INDEX,
        ),
    )


class _LossInputs(NamedTuple):
    token_hidden_states: Tensor
    token_labels: Tensor | None
    copy_mask: Tensor | None
    edit_mask: Tensor | None


def _prepare_loss_inputs(
    hidden_states: Tensor,
    labels: Tensor | None,
    attention_mask: Tensor | None,
    vocab_size: int,
    copy_token_id: int | None,
) -> _LossInputs:
    """Prepare masks and compact token targets for the three losses."""
    if labels is None:
        return _LossInputs(hidden_states, None, None, None)

    copy_mask, edit_mask = _label_masks(
        labels=labels,
        attention_mask=attention_mask,
        vocab_size=vocab_size,
        copy_token_id=copy_token_id,
    )
    token_hidden_states, token_labels = _compact_non_copy_tokens(
        hidden_states=hidden_states,
        labels=labels,
        attention_mask=attention_mask,
        vocab_size=vocab_size,
        copy_token_id=copy_token_id,
        non_copy_mask=edit_mask,
    )
    return _LossInputs(
        token_hidden_states=token_hidden_states,
        token_labels=token_labels,
        copy_mask=copy_mask,
        edit_mask=edit_mask,
    )


def _masked_gate_loss(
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


def _token_cross_entropy(logits: Tensor, labels: Tensor | None) -> Tensor:
    """Compute vocabulary CE, or a graph-connected zero without targets."""
    if labels is None or labels.numel() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=_LABEL_IGNORE_INDEX,
    )


class RegenLMOutput(NamedTuple):
    """Logits and component losses returned by ``RegenLM``."""

    logits: Tensor
    copy_logits: Tensor
    copy_loss: Tensor
    edit_loss: Tensor
    token_loss: Tensor


class RegenLMGenerationOutput(NamedTuple):
    """Reconstructed and pre-substitution token sequences from generation."""

    sequences: Tensor
    predicted_ids: Tensor


class RegenLM(Qwen3ForCausalLM):
    """Qwen3 with bidirectional self-attention and a copy/edit gate."""

    is_causal = False

    def __init__(self, config):
        # Qwen3 constructs its attention mask from the config, rather than from
        # the top-level model's ``is_causal`` attribute.  Set this before the
        # decoder is initialized so Transformers' mask builder consistently
        # selects a bidirectional mask, including for padded batches.
        config.is_causal = False
        super().__init__(config)

        self.copy_gate = nn.Linear(config.hidden_size, 1)
        for module in self.modules():
            if hasattr(module, "is_causal"):
                module.is_causal = False

    def forward_backbone(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        cache_position=None,
        **kwargs,
    ) -> Tensor:
        """Run the decoder up to, but not including, the output heads."""
        kwargs.pop("return_dict", None)
        outputs = self.get_decoder()(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            return_dict=True,
            **kwargs,
        )
        return outputs.last_hidden_state

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        cache_position=None,
        logits_to_keep=0,
        **kwargs,
    ) -> RegenLMOutput:
        """Run the backbone and project its final states through both heads."""
        hidden_states = self.forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )

        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        hidden_states = hidden_states[:, slice_indices, :]
        copy_logits = self.copy_gate(hidden_states)

        sliced_labels = labels[:, slice_indices] if labels is not None else None
        sliced_attention_mask = (
            attention_mask[:, slice_indices]
            if attention_mask is not None and labels is not None
            else None
        )
        unembedding = self.get_output_embeddings()
        loss_inputs = _prepare_loss_inputs(
            hidden_states=hidden_states,
            labels=sliced_labels,
            attention_mask=sliced_attention_mask,
            vocab_size=unembedding.out_features,
            copy_token_id=getattr(self, "copy_token_id", None),
        )
        logits = unembedding(loss_inputs.token_hidden_states)

        return RegenLMOutput(
            logits=logits,
            copy_logits=copy_logits,
            copy_loss=_masked_gate_loss(copy_logits, loss_inputs.copy_mask, 1.0),
            edit_loss=_masked_gate_loss(copy_logits, loss_inputs.edit_mask, 0.0),
            token_loss=_token_cross_entropy(logits, loss_inputs.token_labels),
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        copy_threshold: float = 0.5,
        **kwargs,
    ) -> RegenLMGenerationOutput:
        """Return reconstructed and ``[COPY]``-preserving predictions."""
        if input_ids.ndim != 2:
            raise ValueError("Expected input IDs shaped [B, T].")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError(
                "The attention mask and input IDs must have matching shapes."
            )
        if not 0.0 <= copy_threshold <= 1.0:
            raise ValueError("The copy threshold must be between 0 and 1.")
        copy_token_id = getattr(self, "copy_token_id", None)
        if copy_token_id is None:
            raise ValueError("RegenLM generation requires a copy_token_id.")

        hidden_states = self.forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        if hidden_states.shape[:2] != input_ids.shape:
            raise ValueError(
                "Hidden states and input IDs must have matching batch and sequence "
                "dimensions."
            )

        copy_probabilities = self.copy_gate(hidden_states).squeeze(-1).sigmoid()
        valid_mask = torch.ones_like(copy_probabilities, dtype=torch.bool)
        if attention_mask is not None:
            valid_mask &= attention_mask.to(dtype=torch.bool)
        edit_mask = copy_probabilities.lt(copy_threshold) & valid_mask
        copy_mask = ~edit_mask & valid_mask

        generated_ids = input_ids.clone()
        predicted_ids = input_ids.clone()
        predicted_ids[copy_mask] = int(copy_token_id)
        if edit_mask.any():
            edit_logits = self.get_output_embeddings()(hidden_states[edit_mask])
            edit_ids = edit_logits.argmax(dim=-1).to(dtype=input_ids.dtype)
            generated_ids[edit_mask] = edit_ids
            predicted_ids[edit_mask] = edit_ids
        return RegenLMGenerationOutput(
            sequences=generated_ids,
            predicted_ids=predicted_ids,
        )
