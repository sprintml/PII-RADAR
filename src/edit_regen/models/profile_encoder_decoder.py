"""Profile encoder, projector, and frozen one-pass decoder composition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.modeling_outputs import CausalLMOutput

from src.edit_regen.config import ProfileEncoderConfig, ProfileProjectorConfig

from .profile_encoder import ProfileEncoder
from .profile_projector import ProfileProjector


class ProfileDecodeOutput(NamedTuple):
    """Dense decoder logits and their target-aligned validity mask."""

    logits: Tensor
    prediction_mask: Tensor


def _valid_attention_mask(input_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
    if input_ids.ndim != 2:
        raise ValueError("input_ids must be shaped [batch, sequence]")
    if attention_mask is None:
        return torch.ones_like(input_ids, dtype=torch.bool)
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask and input_ids must have matching shapes")
    if attention_mask.dtype != torch.bool and not torch.all(
        (attention_mask == 0) | (attention_mask == 1)
    ):
        raise ValueError("attention_mask values must be either zero or one")
    return attention_mask.to(device=input_ids.device, dtype=torch.bool)


def _pack_labels(labels: Tensor, valid_mask: Tensor, max_length: int) -> Tensor:
    """Compact mask-valid labels into a right-padded target tensor."""
    packed = labels.new_full((labels.shape[0], max_length), -100)
    packed_positions = valid_mask.long().cumsum(dim=1) - 1
    rows = torch.arange(labels.shape[0], device=labels.device).unsqueeze(1)
    rows = rows.expand_as(labels)
    packed[rows[valid_mask], packed_positions[valid_mask]] = labels[valid_mask]
    return packed


class ProfileEncoderDecoder(nn.Module):
    """Map profiles to one proto-token and reconstruct them in one LLM pass."""

    main_input_name = "input_ids"

    def __init__(
        self,
        decoder: nn.Module,
        encoder_config: ProfileEncoderConfig,
        projector_config: ProfileProjectorConfig,
        profile_token_ids: Mapping[str, int] | Sequence[int],
        *,
        base_model_name_or_path: str | None = None,
        tokenizer_fingerprint: str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(encoder_config, ProfileEncoderConfig):
            raise TypeError("encoder_config must be a ProfileEncoderConfig")
        if not isinstance(projector_config, ProfileProjectorConfig):
            raise TypeError("projector_config must be a ProfileProjectorConfig")

        get_input_embeddings = getattr(decoder, "get_input_embeddings", None)
        get_output_embeddings = getattr(decoder, "get_output_embeddings", None)
        get_decoder = getattr(decoder, "get_decoder", None)
        if not all(
            callable(method)
            for method in (get_input_embeddings, get_output_embeddings, get_decoder)
        ):
            raise TypeError(
                "decoder must expose get_input_embeddings, "
                "get_output_embeddings, and get_decoder"
            )
        embedding_layer = get_input_embeddings()
        output_layer = get_output_embeddings()
        if not isinstance(embedding_layer, nn.Embedding):
            raise TypeError("decoder input embeddings must be an nn.Embedding")
        if not isinstance(output_layer, nn.Linear):
            raise TypeError("decoder output embeddings must be an nn.Linear")
        if output_layer.in_features != embedding_layer.embedding_dim:
            raise ValueError("decoder input and output embedding widths must match")

        if isinstance(profile_token_ids, Mapping):
            token_mapping = {
                str(token): int(token_id)
                for token, token_id in profile_token_ids.items()
            }
        else:
            token_mapping = {
                str(index): int(token_id)
                for index, token_id in enumerate(profile_token_ids)
            }
        marker_ids = tuple(token_mapping.values())
        if not marker_ids:
            raise ValueError("profile_token_ids must contain at least one token")
        if len(set(marker_ids)) != len(marker_ids):
            raise ValueError("profile_token_ids must be unique")
        if any(
            token_id < 0
            or token_id >= embedding_layer.num_embeddings
            or token_id >= output_layer.out_features
            for token_id in marker_ids
        ):
            raise ValueError("profile token IDs must fit the decoder vocabulary")

        decoder.requires_grad_(False)
        decoder_config = getattr(decoder, "config", None)
        if decoder_config is None:
            raise TypeError("decoder must expose a config")
        decoder_config.is_causal = encoder_config.decoder_is_causal
        decoder_config.use_cache = False
        for module in decoder.modules():
            if hasattr(module, "is_causal"):
                module.is_causal = encoder_config.decoder_is_causal
        decoder.eval()

        self.decoder = decoder
        self.config = decoder_config
        self.base_model_name_or_path = (
            str(base_model_name_or_path)
            if base_model_name_or_path is not None
            else str(getattr(decoder_config, "_name_or_path", ""))
        )
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.profile_token_mapping = token_mapping
        self.register_buffer(
            "profile_token_ids",
            torch.tensor(marker_ids, device=embedding_layer.weight.device),
            persistent=False,
        )

        self.encoder = ProfileEncoder(
            embedding_layer,
            encoder_config,
            marker_token_ids=marker_ids,
        )
        self.projector = ProfileProjector(
            encoder_config.hidden_dim,
            embedding_layer,
            projector_config,
        )

        with torch.no_grad():
            embedding_float = embedding_layer.weight.detach().float()
            embedding_mean = embedding_float.mean().item()
            embedding_std = embedding_float.std(unbiased=False).item()
            canvas = torch.empty(
                embedding_layer.embedding_dim,
                device=embedding_layer.weight.device,
                dtype=embedding_layer.weight.dtype,
            )
            canvas.normal_(mean=embedding_mean, std=embedding_std)
            marker_output_weight = output_layer.weight.detach()[
                self.profile_token_ids
            ].clone()

        self.canvas_embedding = nn.Parameter(canvas)
        self.profile_output_weight = nn.Parameter(marker_output_weight)
        if output_layer.bias is None:
            self.register_parameter("profile_output_bias", None)
        else:
            self.profile_output_bias = nn.Parameter(
                output_layer.bias.detach()[self.profile_token_ids].clone()
            )

    @property
    def embedding_dim(self) -> int:
        return int(self.decoder.get_input_embeddings().embedding_dim)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.decoder.get_input_embeddings()

    def get_output_embeddings(self) -> nn.Linear:
        return self.decoder.get_output_embeddings()

    def train(self, mode: bool = True):
        super().train(mode)
        self.decoder.eval()
        return self

    def gradient_checkpointing_enable(self, *args, **kwargs):
        method = getattr(self.decoder, "gradient_checkpointing_enable")
        return method(*args, **kwargs)

    def gradient_checkpointing_disable(self):
        method = getattr(self.decoder, "gradient_checkpointing_disable")
        return method()

    def encode(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Return pooled encoder-width profile representations."""
        return self.encoder(input_ids, attention_mask)

    def project(self, encoded_profiles: Tensor) -> Tensor:
        """Return profile representations in the LLM token embedding space."""
        return self.projector(encoded_profiles)

    def _dense_logits(self, hidden_states: Tensor) -> Tensor:
        output_layer = self.get_output_embeddings()
        bias = output_layer.bias.detach() if output_layer.bias is not None else None
        logits = F.linear(hidden_states, output_layer.weight.detach(), bias)
        marker_logits = F.linear(
            hidden_states,
            self.profile_output_weight,
            self.profile_output_bias,
        )
        marker_indices = self.profile_token_ids.view(1, 1, -1).expand(
            hidden_states.shape[0],
            hidden_states.shape[1],
            -1,
        )
        return logits.scatter(dim=-1, index=marker_indices, src=marker_logits)

    def decode(
        self,
        projected_profiles: Tensor,
        output_lengths: Tensor | Sequence[int],
    ) -> ProfileDecodeOutput:
        """Decode projected profiles into all target-token logits in one pass."""
        if projected_profiles.ndim != 2:
            raise ValueError("projected_profiles must be shaped [batch, embedding]")
        if projected_profiles.shape[1] != self.embedding_dim:
            raise ValueError(
                "projected profile width must match the decoder embedding width"
            )
        lengths = torch.as_tensor(
            output_lengths,
            device=projected_profiles.device,
            dtype=torch.long,
        )
        if lengths.ndim != 1 or lengths.shape[0] != projected_profiles.shape[0]:
            raise ValueError("output_lengths must contain one value per profile")
        if not lengths.gt(0).all():
            raise ValueError("output_lengths must be positive")

        max_length = int(lengths.max().item())
        decoder_limit = getattr(self.config, "max_position_embeddings", None)
        if decoder_limit is not None and max_length + 1 > int(decoder_limit):
            raise ValueError(
                "decoder sequence length exceeds max_position_embeddings: "
                f"{max_length + 1} > {decoder_limit}"
            )

        positions = torch.arange(max_length, device=projected_profiles.device)
        prediction_mask = positions.unsqueeze(0) < lengths.unsqueeze(1)
        decoder_attention_mask = torch.cat(
            (
                torch.ones(
                    projected_profiles.shape[0],
                    1,
                    device=projected_profiles.device,
                    dtype=torch.bool,
                ),
                prediction_mask,
            ),
            dim=1,
        )
        canvas = self.canvas_embedding.view(1, 1, -1).expand(
            projected_profiles.shape[0], max_length, -1
        )
        decoder_inputs = torch.cat(
            (projected_profiles.unsqueeze(1), canvas),
            dim=1,
        )
        position_ids = decoder_attention_mask.long().cumsum(dim=1) - 1
        position_ids.masked_fill_(~decoder_attention_mask, 0)
        decoder_outputs = self.decoder.get_decoder()(
            inputs_embeds=decoder_inputs,
            attention_mask=decoder_attention_mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )
        logits = self._dense_logits(decoder_outputs.last_hidden_state)
        return ProfileDecodeOutput(logits=logits, prediction_mask=prediction_mask)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        num_items_in_batch: Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        """Encode profiles and return one-pass dense logits with optional CE."""
        kwargs.pop("return_dict", None)
        requested_cache = kwargs.pop("use_cache", False)
        if requested_cache:
            raise ValueError("ProfileEncoderDecoder does not support cached decoding")
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected ProfileEncoderDecoder arguments: {unknown}")

        valid_mask = _valid_attention_mask(input_ids, attention_mask)
        if not valid_mask.any(dim=1).all():
            raise ValueError("each profile must contain at least one valid token")
        lengths = valid_mask.sum(dim=1)
        projected = self.project(self.encode(input_ids, valid_mask))
        decoded = self.decode(projected, lengths)

        loss = None
        if labels is not None:
            if labels.ndim != 2 or labels.shape != input_ids.shape:
                raise ValueError(
                    "labels must be shaped [batch, sequence] matching input_ids"
                )
            packed_labels = _pack_labels(
                labels,
                valid_mask,
                decoded.logits.shape[1] - 1,
            )
            ignored_prefix = packed_labels.new_full((labels.shape[0], 1), -100)
            expanded_labels = torch.cat((ignored_prefix, packed_labels), dim=1)
            loss = self.decoder.loss_function(
                logits=decoded.logits,
                labels=expanded_labels,
                vocab_size=decoded.logits.shape[-1],
                num_items_in_batch=num_items_in_batch,
            )
        return CausalLMOutput(loss=loss, logits=decoded.logits)

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return identity metadata required to restore an adapter checkpoint."""
        return {
            "checkpoint_type": "profile_encoder_decoder_adapter",
            "format_version": 1,
            "base_model_name_or_path": self.base_model_name_or_path,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "profile_token_mapping": dict(self.profile_token_mapping),
            "decoder_is_causal": bool(self.config.is_causal),
        }

    def checkpoint_state_dict(self) -> dict[str, Tensor]:
        """Return only parameters trained by this profile stack."""
        complete_state = self.state_dict()
        trainable_names = {
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        return {
            name: complete_state[name]
            for name in sorted(trainable_names)
            if name in complete_state
        }
