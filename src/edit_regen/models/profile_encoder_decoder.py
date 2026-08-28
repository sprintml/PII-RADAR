"""Profile encoder, projector, and frozen one-pass decoder composition."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.modeling_outputs import CausalLMOutput

from src.edit_regen.config import (
    DecoderLoRAConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
)

from .lora import LoRAInventory, inject_qwen_attention_lora
from .profile_encoder import ModernBertProfileEncoder, ProfileEncoder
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
        *,
        encoder_model: nn.Module | None = None,
        decoder_lora_config: DecoderLoRAConfig | None = None,
        base_model_name_or_path: str | None = None,
        qwen_revision: str | None = None,
        qwen_source_sha256: str | None = None,
        tokenizer_fingerprint: str | None = None,
        encoder_tokenizer_fingerprint: str | None = None,
        profile_serialization: str,
        initialization_ancestry: dict[str, object] | None = None,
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

        if not isinstance(profile_serialization, str) or not profile_serialization:
            raise ValueError("profile_serialization must be a non-empty string")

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

        lora_config = decoder_lora_config or DecoderLoRAConfig()
        lora_config.validate()
        self.decoder_lora_inventory: LoRAInventory | None = None
        if lora_config.rank:
            expected_layers = (
                28
                if str(base_model_name_or_path or "").rstrip("/")
                .endswith("Qwen3-0.6B")
                else None
            )
            self.decoder_lora_inventory = inject_qwen_attention_lora(
                decoder,
                rank=lora_config.rank,
                alpha=lora_config.alpha,
                dropout=lora_config.dropout,
                targets=lora_config.targets,
                expected_layers=expected_layers,
            )

        self.decoder = decoder
        self.config = decoder_config
        self.base_model_name_or_path = (
            str(base_model_name_or_path)
            if base_model_name_or_path is not None
            else str(getattr(decoder_config, "_name_or_path", ""))
        )
        self.qwen_revision = qwen_revision
        self.qwen_source_sha256 = qwen_source_sha256
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.encoder_tokenizer_fingerprint = encoder_tokenizer_fingerprint
        self.profile_serialization = profile_serialization
        self.encoder_kind = encoder_config.kind
        self.initialization_ancestry = dict(initialization_ancestry or {})
        if not self.initialization_ancestry:
            self.initialization_ancestry = {
                "encoder_initialization": (
                    "pretrained" if encoder_config.pretrained else "random"
                ),
                "warm_start": None,
            }
        if self.decoder_lora_inventory is not None:
            self.initialization_ancestry["decoder_lora"] = {
                "fresh": True,
                "loaded_from_checkpoint": False,
                "initial_a_sha256": self.decoder_lora_inventory.initial_a_sha256,
                "initial_b_sha256": self.decoder_lora_inventory.initial_b_sha256,
            }

        if encoder_config.kind == "scratch":
            if encoder_model is not None:
                raise ValueError("scratch profile encoders cannot receive encoder_model")
            self.encoder = ProfileEncoder(embedding_layer, encoder_config)
        else:
            if encoder_model is None:
                raise ValueError("ModernBERT profile encoders require encoder_model")
            self.encoder = ModernBertProfileEncoder(encoder_model, encoder_config)
        self.projector = ProfileProjector(
            self.encoder.output_dim,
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
                dtype=torch.float32,
            )
            canvas.normal_(mean=embedding_mean, std=embedding_std)

        self.canvas_embedding = nn.Parameter(canvas)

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
        decoder_method = getattr(self.decoder, "gradient_checkpointing_enable")
        decoder_method(*args, **kwargs)
        encoder_model = getattr(self.encoder, "model", None)
        encoder_method = getattr(encoder_model, "gradient_checkpointing_enable", None)
        if callable(encoder_method):
            encoder_method(*args, **kwargs)

    def gradient_checkpointing_disable(self):
        decoder_method = getattr(self.decoder, "gradient_checkpointing_disable")
        decoder_method()
        encoder_model = getattr(self.encoder, "model", None)
        encoder_method = getattr(encoder_model, "gradient_checkpointing_disable", None)
        if callable(encoder_method):
            encoder_method()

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
        return F.linear(hidden_states, output_layer.weight.detach(), bias)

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
        decoder_dtype = self.get_input_embeddings().weight.dtype
        decoder_inputs = decoder_inputs.to(dtype=decoder_dtype)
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
        encoder_input_ids: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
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
        if encoder_input_ids is None:
            encoder_input_ids = input_ids
        if encoder_attention_mask is None:
            encoder_attention_mask = (
                valid_mask
                if encoder_input_ids.shape == input_ids.shape
                else torch.ones_like(encoder_input_ids, dtype=torch.bool)
            )
        projected = self.project(
            self.encode(encoder_input_ids, encoder_attention_mask)
        )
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
        encoder_config = self.encoder.config
        lora_inventory = self.decoder_lora_inventory
        return {
            "checkpoint_type": "profile_encoder_decoder_adapter",
            "format_version": 4,
            "base_model_name_or_path": self.base_model_name_or_path,
            "qwen_revision": self.qwen_revision,
            "qwen_source_sha256": self.qwen_source_sha256,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "profile_serialization": self.profile_serialization,
            "trainable_dtype": "float32",
            "decoder_is_causal": bool(self.config.is_causal),
            "qwen_attention_mode": (
                "causal" if self.config.is_causal else "bidirectional"
            ),
            "encoder_kind": self.encoder_kind,
            "encoder_repository": (
                encoder_config.repository if self.encoder_kind == "modernbert" else None
            ),
            "encoder_revision": (
                encoder_config.revision if self.encoder_kind == "modernbert" else None
            ),
            "encoder_pooling": (
                encoder_config.pooling if self.encoder_kind == "modernbert" else "masked_mean"
            ),
            "encoder_pretrained_initialization": bool(
                encoder_config.pretrained
            ),
            "encoder_tokenizer_fingerprint": self.encoder_tokenizer_fingerprint,
            "encoder_topology": {
                "kind": self.encoder_kind,
                "output_dim": int(self.encoder.output_dim),
                "depth": int(
                    getattr(
                        getattr(self.encoder, "model", None),
                        "config",
                        encoder_config,
                    ).num_hidden_layers
                    if self.encoder_kind == "modernbert"
                    else encoder_config.depth
                ),
            },
            "projector_topology": {
                "input_dim": self.projector.input_dim,
                "intermediate_dim": self.projector.config.intermediate_dim,
                "output_dim": self.projector.output_dim,
                "activation": type(self.projector.activation).__name__,
                "normalization": type(self.projector.output_norm).__name__,
            },
            "lora_topology": {
                "rank": 0 if lora_inventory is None else lora_inventory.rank,
                "alpha": None if lora_inventory is None else lora_inventory.alpha,
                "dropout": 0.0 if lora_inventory is None else lora_inventory.dropout,
                "targets": [] if lora_inventory is None else list(lora_inventory.targets),
                "modules": 0 if lora_inventory is None else len(lora_inventory.module_names),
            },
            "initialization_ancestry": dict(self.initialization_ancestry),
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
