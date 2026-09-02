"""Profile encoder, projector, and frozen one-pass decoder composition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.utils import ModelOutput

from src.edit_regen.config import (
    DecoderLoRAConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileQFormerConfig,
)

from .lora import LoRAInventory, inject_qwen_attention_lora
from .fixed_noise import (
    apply_fixed_empirical_noise,
    load_fixed_noise_statistics,
)
from .profile_encoder import (
    ModernBERTwQFormer,
    ModernBertProfileEncoder,
    ProfileEncoder,
)
from .profile_projector import ProfileProjector


@dataclass
class ProfileEncoderDecoderOutput(ModelOutput):
    """Dense reconstruction logits and the per-token loss view."""

    loss: Tensor | None = None
    logits: Tensor | None = None
    reconstruction_token_nll: Tensor | None = None


class ProfileDecodeOutput(NamedTuple):
    """Dense decoder logits and their target-aligned validity mask."""

    logits: Tensor
    prediction_mask: Tensor
    prefix_length: int

    @property
    def target_logits(self) -> Tensor:
        """Return the L next-token logits aligned one-to-one with targets."""
        start = int(self.prefix_length) - 1
        width = int(self.prediction_mask.shape[1])
        return self.logits[:, start : start + width]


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


def reconstruction_token_nll(logits: Tensor, packed_labels: Tensor) -> Tensor:
    """Return per-token negative log likelihood, zero where ignored."""
    if logits.ndim != 3 or packed_labels.ndim != 2:
        raise ValueError("logits and packed_labels have invalid ranks")
    if logits.shape[:2] != packed_labels.shape:
        raise ValueError("logits and packed_labels must align by batch and token")
    supervised = packed_labels.ne(-100)
    if not supervised.any(dim=1).all():
        raise ValueError("each profile must contain at least one supervised label")
    safe_labels = packed_labels.masked_fill(~supervised, 0)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        token_nll = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            safe_labels.reshape(-1),
            reduction="none",
        ).reshape_as(safe_labels)
        token_nll = token_nll * supervised.to(dtype=torch.float32)
    return token_nll


def _pack_labels(labels: Tensor, valid_mask: Tensor, max_length: int) -> Tensor:
    """Compact mask-valid labels into a right-padded target tensor."""
    packed = labels.new_full((labels.shape[0], max_length), -100)
    packed_positions = valid_mask.long().cumsum(dim=1) - 1
    rows = torch.arange(labels.shape[0], device=labels.device).unsqueeze(1)
    rows = rows.expand_as(labels)
    packed[rows[valid_mask], packed_positions[valid_mask]] = labels[valid_mask]
    return packed


class ProfileEncoderDecoder(nn.Module):
    """Map profiles to fixed-count proto-tokens and reconstruct in one LLM pass."""

    main_input_name = "input_ids"

    def __init__(
        self,
        decoder: nn.Module,
        encoder_config: ProfileEncoderConfig,
        projector_config: ProfileProjectorConfig,
        *,
        encoder_model: nn.Module | None = None,
        qformer_config: ProfileQFormerConfig | None = None,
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
        ignored_at_inference = set(
            getattr(self.config, "keys_to_ignore_at_inference", ()) or ()
        )
        ignored_at_inference.add("reconstruction_token_nll")
        self.config.keys_to_ignore_at_inference = sorted(ignored_at_inference)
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
            if qformer_config is not None:
                raise ValueError("scratch encoders cannot receive qformer_config")
            if encoder_model is not None:
                raise ValueError("scratch profile encoders cannot receive encoder_model")
            self.encoder = ProfileEncoder(embedding_layer, encoder_config)
        elif encoder_config.kind == "modernbert":
            if qformer_config is not None:
                raise ValueError("mean-pooled ModernBERT cannot receive qformer_config")
            if encoder_model is None:
                raise ValueError("ModernBERT profile encoders require encoder_model")
            self.encoder = ModernBertProfileEncoder(encoder_model, encoder_config)
        else:
            if encoder_model is None or qformer_config is None:
                raise ValueError(
                    "ModernBERT Q-Former encoders require encoder_model and qformer_config"
                )
            self.encoder = ModernBERTwQFormer(
                encoder_model, encoder_config, qformer_config
            )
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
        self._fixed_noise_enabled = False
        self._fixed_noise_target_scale = 0.0
        self._fixed_noise_active_scale = 0.0
        self._fixed_noise_ramp_steps = 0
        self._fixed_noise_stats_path: str | None = None
        self._fixed_noise_stats_sha256: str | None = None
        self._fixed_noise_source_artifact_sha256: str | None = None
        self._fixed_noise_profile_count = 0
        self._fixed_noise_checkpoint_era_lora = False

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
        """Return profile slots shaped ``[batch, slots, encoder width]``."""
        return self.encoder(input_ids, attention_mask)

    def project(self, encoded_profiles: Tensor) -> Tensor:
        """Return profile representations in the LLM token embedding space."""
        return self.projector(encoded_profiles)

    @property
    def output_slots(self) -> int:
        return int(self.encoder.output_slots)

    @property
    def fixed_noise_enabled(self) -> bool:
        return bool(self._fixed_noise_enabled)

    @property
    def fixed_noise_target_scale(self) -> float:
        return float(self._fixed_noise_target_scale)

    @property
    def fixed_noise_active_scale(self) -> float:
        return float(self._fixed_noise_active_scale)

    @property
    def fixed_noise_ramp_steps(self) -> int:
        return int(self._fixed_noise_ramp_steps)

    def configure_fixed_noise(
        self,
        statistics_path: str,
        *,
        target_scale: float,
        ramp_steps: int,
        checkpoint_era_lora: bool = True,
    ) -> None:
        """Enable fixed-noise continuation after restoring the baseline adapter."""
        if self._fixed_noise_enabled:
            raise RuntimeError("Fixed-noise continuation is already configured")
        target_scale = float(target_scale)
        if not torch.isfinite(torch.tensor(target_scale)) or target_scale < 0:
            raise ValueError("target_scale must be finite and non-negative")
        if isinstance(ramp_steps, bool) or int(ramp_steps) < 2:
            raise ValueError("ramp_steps must be an integer of at least two")
        if not isinstance(checkpoint_era_lora, bool):
            raise TypeError("checkpoint_era_lora must be a boolean")
        statistics = load_fixed_noise_statistics(
            statistics_path,
            expected_dimension=int(self.encoder.output_dim),
        )
        self.register_buffer(
            "fixed_noise_coordinate_mean",
            statistics.coordinate_mean.clone(),
            persistent=True,
        )
        self.register_buffer(
            "fixed_noise_coordinate_std",
            statistics.coordinate_std.clone(),
            persistent=True,
        )
        self._fixed_noise_enabled = True
        self._fixed_noise_target_scale = target_scale
        self._fixed_noise_active_scale = 0.0
        self._fixed_noise_ramp_steps = int(ramp_steps)
        self._fixed_noise_stats_path = str(statistics.path)
        self._fixed_noise_stats_sha256 = statistics.sha256
        self._fixed_noise_source_artifact_sha256 = (
            statistics.source_artifact_sha256
        )
        self._fixed_noise_profile_count = statistics.profile_count
        self._fixed_noise_checkpoint_era_lora = checkpoint_era_lora
        self.canvas_embedding.requires_grad_(False)
        if checkpoint_era_lora:
            from .lora import LoRALinear

            adapters = [
                module for module in self.decoder.modules()
                if isinstance(module, LoRALinear)
            ]
            if not adapters:
                raise ValueError(
                    "Checkpoint-era arithmetic requires decoder LoRA adapters"
                )
            for adapter in adapters:
                adapter.use_checkpoint_era_arithmetic(True)

    def set_fixed_noise_scale(self, scale: float) -> None:
        if not self._fixed_noise_enabled:
            raise RuntimeError("Fixed-noise continuation is not configured")
        scale = float(scale)
        if (
            not torch.isfinite(torch.tensor(scale))
            or scale < 0
            or scale > self._fixed_noise_target_scale + 1e-12
        ):
            raise ValueError("active scale must be within [0, target_scale]")
        self._fixed_noise_active_scale = scale

    def _apply_training_fixed_noise(self, encoded: Tensor) -> Tensor:
        if not self._fixed_noise_enabled or not self.training:
            return encoded
        with torch.autocast(device_type=encoded.device.type, enabled=False):
            return apply_fixed_empirical_noise(
                encoded,
                self.fixed_noise_coordinate_std,
                scale=self._fixed_noise_active_scale,
            )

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
        if projected_profiles.ndim != 3:
            raise ValueError(
                "projected_profiles must be shaped [batch, slots, embedding]"
            )
        if projected_profiles.shape[1] <= 0:
            raise ValueError("projected_profiles must contain at least one slot")
        if projected_profiles.shape[2] != self.embedding_dim:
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
        prefix_length = int(projected_profiles.shape[1])
        if (
            decoder_limit is not None
            and max_length + prefix_length > int(decoder_limit)
        ):
            raise ValueError(
                "decoder sequence length exceeds max_position_embeddings: "
                f"{max_length + prefix_length} > {decoder_limit}"
            )

        positions = torch.arange(max_length, device=projected_profiles.device)
        prediction_mask = positions.unsqueeze(0) < lengths.unsqueeze(1)
        decoder_attention_mask = torch.cat(
            (
                torch.ones(
                    projected_profiles.shape[0],
                    prefix_length,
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
            (projected_profiles, canvas),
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
        return ProfileDecodeOutput(
            logits=logits,
            prediction_mask=prediction_mask,
            prefix_length=prefix_length,
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        encoder_input_ids: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        num_items_in_batch: Tensor | None = None,
        **kwargs,
    ) -> ProfileEncoderDecoderOutput:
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
        encoded = self.encode(encoder_input_ids, encoder_attention_mask)
        encoded = self._apply_training_fixed_noise(encoded)
        projected = self.project(encoded)
        decoded = self.decode(projected, lengths)

        loss = None
        token_nll = None
        if labels is not None:
            if labels.ndim != 2 or labels.shape != input_ids.shape:
                raise ValueError(
                    "labels must be shaped [batch, sequence] matching input_ids"
                )
            packed_labels = _pack_labels(
                labels,
                valid_mask,
                decoded.target_logits.shape[1],
            )
            # The target logits already align one-to-one with the packed
            # labels, so the per-token view reproduces the shifted causal-LM
            # cross entropy while also feeding the reporting split.
            token_nll = reconstruction_token_nll(
                decoded.target_logits,
                packed_labels,
            )
            denominator = (
                packed_labels.ne(-100).sum()
                if num_items_in_batch is None
                else num_items_in_batch
            )
            if torch.is_tensor(denominator):
                denominator = denominator.to(device=token_nll.device)
            loss = token_nll.sum() / denominator
            token_nll = token_nll.detach()
        return ProfileEncoderDecoderOutput(
            loss=loss,
            logits=decoded.logits,
            reconstruction_token_nll=token_nll,
        )

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return identity metadata required to restore an adapter checkpoint."""
        encoder_config = self.encoder.config
        lora_inventory = self.decoder_lora_inventory
        metadata = {
            "checkpoint_type": "profile_encoder_decoder_adapter",
            "format_version": 5,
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
                encoder_config.repository
                if self.encoder_kind in {"modernbert", "modernbert_qformer"}
                else None
            ),
            "encoder_revision": (
                encoder_config.revision
                if self.encoder_kind in {"modernbert", "modernbert_qformer"}
                else None
            ),
            "encoder_pooling": (
                encoder_config.pooling
                if self.encoder_kind in {"modernbert", "modernbert_qformer"}
                else "masked_mean"
            ),
            "encoder_pretrained_initialization": bool(
                encoder_config.pretrained
            ),
            "encoder_tokenizer_fingerprint": self.encoder_tokenizer_fingerprint,
            "encoder_topology": {
                "kind": self.encoder_kind,
                "output_dim": int(self.encoder.output_dim),
                "output_slots": int(self.encoder.output_slots),
                "depth": int(
                    getattr(
                        getattr(self.encoder, "model", None),
                        "config",
                        encoder_config,
                    ).num_hidden_layers
                    if self.encoder_kind in {"modernbert", "modernbert_qformer"}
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
        if self.encoder_kind == "modernbert_qformer":
            qformer = self.encoder.qformer_config
            metadata["qformer_topology"] = {
                "num_query_tokens": qformer.num_query_tokens,
                "num_attention_heads": qformer.num_attention_heads,
                "intermediate_dim": qformer.intermediate_dim,
                "dropout": qformer.dropout,
                "layer_norm_eps": qformer.layer_norm_eps,
                "depth": 1,
            }
        if self._fixed_noise_enabled:
            metadata["fixed_noise"] = {
                "kind": "empirical_coordinate_gaussian",
                "latent_dimension": int(self.encoder.output_dim),
                "target_scale": self._fixed_noise_target_scale,
                "ramp_steps": self._fixed_noise_ramp_steps,
                "statistics_sha256": self._fixed_noise_stats_sha256,
                "source_artifact_sha256": (
                    self._fixed_noise_source_artifact_sha256
                ),
                "statistics_profiles": self._fixed_noise_profile_count,
                "checkpoint_era_lora_arithmetic": (
                    self._fixed_noise_checkpoint_era_lora
                ),
                "kl_weight": 0.0,
                "variance_learnable": False,
                "canvas_trainable": False,
            }
        return metadata

    def checkpoint_state_dict(self) -> dict[str, Tensor]:
        """Return only parameters trained by this profile stack."""
        complete_state = self.state_dict()
        trainable_names = {
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        selected = {
            name: complete_state[name]
            for name in sorted(trainable_names)
            if name in complete_state
        }
        if self._fixed_noise_enabled:
            selected["fixed_noise_coordinate_mean"] = complete_state[
                "fixed_noise_coordinate_mean"
            ]
            selected["fixed_noise_coordinate_std"] = complete_state[
                "fixed_noise_coordinate_std"
            ]
        return selected
