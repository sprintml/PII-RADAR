"""ReGen model, Qwen3 implementation, and tokenizer."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from transformers import AutoTokenizer, Qwen3ForCausalLM

from .losses import masked_gate_loss, prepare_loss_inputs, token_cross_entropy


@dataclass(frozen=True)
class RegenLMOutput:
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


class RegenLM(ABC):
    """Abstract copy/edit language model mixed into a transformer backbone.

    Concrete implementations must place this class before their Hugging Face
    model class in the inheritance list and implement :meth:`forward_backbone`.
    The remaining forward, loss, and reconstruction behavior is shared.
    """

    is_causal = False

    def __init__(self, config):
        """Initialize the backbone cooperatively, then attach the copy gate."""
        config.is_causal = False
        super().__init__(config)
        self.copy_gate = nn.Linear(config.hidden_size, 1)
        for module in self.modules():
            if hasattr(module, "is_causal"):
                module.is_causal = False

    @abstractmethod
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
        """Return final hidden states shaped ``[batch, sequence, hidden]``."""
        raise NotImplementedError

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
        loss_inputs = prepare_loss_inputs(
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
            copy_loss=masked_gate_loss(copy_logits, loss_inputs.copy_mask, 1.0),
            edit_loss=masked_gate_loss(copy_logits, loss_inputs.edit_mask, 0.0),
            token_loss=token_cross_entropy(logits, loss_inputs.token_labels),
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


class Qwen3RegenLM(RegenLM, Qwen3ForCausalLM):
    """Qwen3 with bidirectional self-attention and ReGen copy/edit heads."""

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
        """Run Qwen3's decoder up to, but not including, the output heads."""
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


COPY_TOKEN = "[COPY]"


class RegenTokenizer(AutoTokenizer):
    """Load a tokenizer with the tokenizer-only copy token registered."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *inputs, **kwargs):
        tokenizer = super().from_pretrained(
            pretrained_model_name_or_path,
            *inputs,
            **kwargs,
        )
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [COPY_TOKEN]},
            replace_extra_special_tokens=False,
        )
        tokenizer.copy_token_id = tokenizer.convert_tokens_to_ids(COPY_TOKEN)
        return tokenizer
