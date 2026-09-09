"""Profile-conditioned extension of the bidirectional ReGen Qwen model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn

from src.edit_regen.config import (
    DecoderLoRAConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileQFormerConfig,
    ProfileVAEConfig,
    TrainableComponentsConfig,
)
from src.edit_regen.data.contracts import (
    TARGET_PROFILE_FIELDS,
    TARGET_PROFILE_SERIALIZATION,
)

from .checkpoints import (
    checkpoint_component_hashes,
    resolve_model_checkpoint,
    sha256_file,
)
from .lora import (
    LoRAInventory,
    inject_qwen_attention_lora,
    merge_qwen_attention_lora,
)
from .profile_encoder import GaussianProfileLatent, ModernBERTwQFormer, ModernBertProfileEncoder
from .profile_projector import ProfileProjector
from .regen import Qwen3RegenLM


class ProfileConditionedQwen3RegenLM(Qwen3RegenLM):
    """ReGen whose story states attend to projected target-profile slots."""

    def attach_profile_conditioning(
        self,
        *,
        encoder_model: nn.Module,
        encoder_config: ProfileEncoderConfig,
        projector_config: ProfileProjectorConfig,
        qformer_config: ProfileQFormerConfig | None = None,
        decoder_lora_config: DecoderLoRAConfig,
        trainable_config: TrainableComponentsConfig,
        base_model_name_or_path: str,
        qwen_revision: str | None,
        tokenizer_fingerprint: str,
        encoder_tokenizer_fingerprint: str,
    ) -> None:
        """Attach the profile stack before importing its trained initialization."""
        if hasattr(self, "encoder"):
            raise RuntimeError("Profile conditioning is already attached")
        if encoder_config.kind not in {"modernbert", "modernbert_qformer"}:
            raise ValueError("Conditioned ReGen currently requires ModernBERT")
        decoder_lora_config.validate()
        trainable_config.validate()

        if encoder_config.kind == "modernbert_qformer":
            if qformer_config is None:
                raise ValueError(
                    "ModernBERT Q-Former conditioning requires qformer_config"
                )
            self.encoder = ModernBERTwQFormer(
                encoder_model, encoder_config, qformer_config
            )
        else:
            if qformer_config is not None:
                raise ValueError(
                    "Mean-pooled ModernBERT cannot receive qformer_config"
                )
            self.encoder = ModernBertProfileEncoder(encoder_model, encoder_config)
        self.projector = ProfileProjector(
            self.encoder.output_dim,
            self.get_input_embeddings(),
            projector_config,
        )
        self.decoder_lora_inventory: LoRAInventory = inject_qwen_attention_lora(
            self,
            rank=decoder_lora_config.rank,
            alpha=decoder_lora_config.alpha,
            dropout=decoder_lora_config.dropout,
            targets=decoder_lora_config.targets,
            expected_layers=(
                28
                if str(base_model_name_or_path).rstrip("/").endswith("Qwen3-0.6B")
                else None
            ),
        )
        self.base_model_name_or_path = str(base_model_name_or_path)
        self.qwen_revision = qwen_revision
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.encoder_tokenizer_fingerprint = encoder_tokenizer_fingerprint
        self.target_profile_serialization = TARGET_PROFILE_SERIALIZATION
        self.target_profile_fields = TARGET_PROFILE_FIELDS
        self.trainable_components = tuple(trainable_config.components)
        self.lora_merged = False
        self.initialization_ancestry: dict[str, object] = {}

    def _attach_reconstruction_posterior(self, metadata: Mapping) -> None:
        """Restore the VAE conditioning topology without introducing trainables."""
        topology = metadata.get("posterior_topology")
        if not isinstance(topology, Mapping):
            raise ValueError("Variational initialization requires posterior_topology")
        required = {
            "input_dim": self.encoder.output_dim,
            "output_dim": self.encoder.output_dim,
            "slots": self.encoder.output_slots,
            "activation": "SiLU",
            "mean_parameterization": "residual_delta",
            "scale_parameterization": "clamped_log_variance",
            "prior": "standard_normal",
        }
        mismatches = {key: (topology.get(key), value) for key, value in required.items()
                      if topology.get(key) != value}
        if mismatches:
            raise ValueError(f"Incompatible reconstruction posterior: {mismatches}")
        if hasattr(self, "posterior"):
            if dict(topology) != self.posterior_topology:
                raise ValueError("Cannot replace an attached posterior with a different topology")
            return
        vae_config = ProfileVAEConfig(**{key: topology[key] for key in
            ("intermediate_dim", "log_variance_init", "min_log_variance", "max_log_variance")})
        vae_config.validate()
        self.posterior = GaussianProfileLatent(self.encoder.output_dim, vae_config).to(
            device=next(self.parameters()).device, dtype=torch.float32)
        self.posterior.requires_grad_(False)
        self.posterior.eval()
        self.posterior_topology = dict(topology)

    def prepare_checkpoint_load(self, metadata: Mapping) -> None:
        """Attach saved conditioning modules before canonical state-key checks."""
        if metadata.get("checkpoint_type") == "profile_conditioned_regen" and metadata.get("format_version") == 3:
            if metadata.get("conditioning") != "posterior_mean":
                raise ValueError("Conditioned ReGen v3 requires posterior-mean conditioning")
            self._attach_reconstruction_posterior(metadata)

    def load_reconstruction_initialization(
        self,
        checkpoint_path: str | Path,
    ) -> Path:
        """Import the complete conditioning stack and decoder LoRAs."""
        if not hasattr(self, "encoder"):
            raise RuntimeError("Attach profile conditioning before initialization")
        path = resolve_model_checkpoint(checkpoint_path)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise TypeError(f"Checkpoint {path} does not contain a mapping")
        metadata = payload.get("metadata")
        source_state = payload.get("state_dict")
        if not isinstance(metadata, Mapping) or not isinstance(source_state, dict):
            raise ValueError("Profile initialization requires an adapter checkpoint")
        variational = metadata.get("checkpoint_type") == "variational_profile_encoder_decoder_adapter"
        supported = metadata.get("format_version") == 2 if variational else metadata.get("format_version") in {4, 5}
        if not supported:
            raise ValueError("Profile initialization requires a deterministic v4/v5 or variational v2 adapter")
        required_metadata = {
            "checkpoint_type": "variational_profile_encoder_decoder_adapter" if variational else "profile_encoder_decoder_adapter",
            "base_model_name_or_path": self.base_model_name_or_path,
            "qwen_revision": self.qwen_revision,
            "qwen_attention_mode": "bidirectional",
            "encoder_kind": self.encoder.kind,
            "encoder_repository": self.encoder.config.repository,
            "encoder_revision": self.encoder.config.revision,
            "encoder_pooling": self.encoder.config.pooling,
            "encoder_tokenizer_fingerprint": self.encoder_tokenizer_fingerprint,
            "profile_serialization": "plain-key-value-v1",
            "projector_topology": {
                "input_dim": self.projector.input_dim,
                "intermediate_dim": self.projector.config.intermediate_dim,
                "output_dim": self.projector.output_dim,
                "activation": type(self.projector.activation).__name__,
                "normalization": type(self.projector.output_norm).__name__,
            },
        }
        if self.encoder.kind == "modernbert_qformer":
            qformer = self.encoder.qformer_config
            required_metadata["qformer_topology"] = {
                "num_query_tokens": qformer.num_query_tokens,
                "num_attention_heads": qformer.num_attention_heads,
                "intermediate_dim": qformer.intermediate_dim,
                "dropout": qformer.dropout,
                "layer_norm_eps": qformer.layer_norm_eps,
                "depth": 1,
            }
        mismatches = {
            key: (metadata.get(key), expected)
            for key, expected in required_metadata.items()
            if metadata.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"Profile initialization metadata mismatch: {mismatches}")
        lora_topology = metadata.get("lora_topology")
        if not isinstance(lora_topology, Mapping) or (
            lora_topology.get("rank") != self.decoder_lora_inventory.rank
            or lora_topology.get("alpha") != self.decoder_lora_inventory.alpha
            or lora_topology.get("dropout") != self.decoder_lora_inventory.dropout
            or tuple(lora_topology.get("targets", ()))
            != self.decoder_lora_inventory.targets
            or lora_topology.get("modules")
            != len(self.decoder_lora_inventory.module_names)
        ):
            raise ValueError("Profile initialization LoRA topology is incompatible")
        source_tokenizer_fingerprint = metadata.get("tokenizer_fingerprint")
        if not isinstance(source_tokenizer_fingerprint, str) or len(
            source_tokenizer_fingerprint
        ) != 64:
            raise ValueError("Profile initialization tokenizer fingerprint is invalid")
        if metadata.get("component_hashes") != checkpoint_component_hashes(source_state):
            raise ValueError("Profile initialization component hashes are invalid")
        if variational:
            self._attach_reconstruction_posterior(metadata)

        selected: dict[str, Tensor] = {}
        for name, value in source_state.items():
            if name.startswith(("encoder.", "projector.")) or (variational and name.startswith("posterior.")):
                selected[name] = value
            elif name.startswith("decoder.") and (
                name.endswith(".lora_A") or name.endswith(".lora_B")
            ):
                selected[name.removeprefix("decoder.")] = value
        current = self.state_dict()
        expected = {
            name
            for name in current
            if name.startswith("encoder.")
            or name.startswith("projector.")
            or name.startswith("posterior.")
            or name.endswith(".lora_A")
            or name.endswith(".lora_B")
        }
        if set(selected) != expected:
            raise ValueError(
                "Profile initialization keys are incompatible; "
                f"missing={sorted(expected - set(selected))}, "
                f"unexpected={sorted(set(selected) - expected)}"
            )
        incompatible = self.load_state_dict(selected, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(
                f"Unexpected profile initialization keys: {incompatible.unexpected_keys}"
            )
        self.initialization_ancestry = {
            "operation": "variational_reconstruction_posterior_mean_warm_start" if variational else "profile_reconstruction_warm_start",
            "source_checkpoint": str(path.resolve()),
            "source_sha256": sha256_file(path),
            "source_format_version": metadata.get("format_version"),
            "transferred_components": ["encoder", "posterior", "projector", "decoder_lora"] if variational else ["encoder", "projector", "decoder_lora"],
            "discarded_components": ["canvas"],
        }
        if variational:
            self.initialization_ancestry["conditioning"] = "posterior_mean"
            self.initialization_ancestry["posterior_component_sha256"] = metadata["component_hashes"]["posterior"]
        return path

    def finalize_trainability(self) -> None:
        """Optionally merge LoRA, then expose exactly the configured components."""
        components = set(self.trainable_components)
        if "full_decoder" in components:
            merge_qwen_attention_lora(self)
            self.lora_merged = True

        self.requires_grad_(False)
        if "encoder" in components:
            self.encoder.requires_grad_(True)
        if "projector" in components:
            self.projector.requires_grad_(True)
        if "copy_gate" in components:
            self.copy_gate.requires_grad_(True)
        if "loras" in components:
            for name, parameter in self.named_parameters():
                if name.endswith(".lora_A") or name.endswith(".lora_B"):
                    parameter.requires_grad_(True)
        if "full_decoder" in components:
            self.model.requires_grad_(True)
            output = self.get_output_embeddings()
            output.requires_grad_(True)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self, "encoder") and "encoder" not in self.trainable_components:
            self.encoder.eval()
        if hasattr(self, "projector") and "projector" not in self.trainable_components:
            self.projector.eval()
        if hasattr(self, "posterior"):
            self.posterior.eval()
        return self

    def gradient_checkpointing_enable(self, *args, **kwargs):
        super().gradient_checkpointing_enable(*args, **kwargs)
        encoder_method = getattr(
            getattr(self, "encoder", None),
            "model",
            None,
        )
        encoder_method = getattr(
            encoder_method,
            "gradient_checkpointing_enable",
            None,
        )
        if callable(encoder_method) and "encoder" in self.trainable_components:
            encoder_method(*args, **kwargs)

    def gradient_checkpointing_disable(self):
        super().gradient_checkpointing_disable()
        encoder_model = getattr(getattr(self, "encoder", None), "model", None)
        encoder_method = getattr(encoder_model, "gradient_checkpointing_disable", None)
        if callable(encoder_method):
            encoder_method()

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
        encoder_input_ids=None,
        encoder_attention_mask=None,
        profile_code=None,
        **kwargs,
    ) -> Tensor:
        """Prepend a projected target profile and return story-aligned states."""
        if encoder_input_ids is None and profile_code is None:
            raise ValueError(
                "Profile-conditioned ReGen requires encoder_input_ids or profile_code"
            )
        if encoder_input_ids is not None and profile_code is not None:
            raise ValueError("Pass either encoder_input_ids or profile_code, not both")
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Pass either input_ids or inputs_embeds, not both")
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Profile-conditioned ReGen requires story inputs")
            inputs_embeds = self.get_input_embeddings()(input_ids)
        if inputs_embeds.ndim != 3:
            raise ValueError("Story embeddings must be shaped [batch, sequence, hidden]")
        batch_size, sequence_length, hidden_size = inputs_embeds.shape
        if encoder_input_ids is not None and encoder_input_ids.shape[0] != batch_size:
            raise ValueError("Profile and story batch sizes must match")
        if profile_code is not None and profile_code.shape != (
            batch_size,
            self.encoder.output_slots,
            self.encoder.output_dim,
        ):
            raise ValueError(
                "profile_code must be shaped [batch, slots, encoder output width]"
            )
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, sequence_length),
                device=inputs_embeds.device,
                dtype=torch.long,
            )
        elif attention_mask.shape != (batch_size, sequence_length):
            raise ValueError("Story attention mask must match story inputs")

        pooled = (
            self.encoder(encoder_input_ids, encoder_attention_mask)
            if profile_code is None
            else profile_code
        )
        # profile_code is always the RAW encoder output, including the shared
        # code cached by two-pass CTC and generation. Transform it exactly once
        # here so gate evaluation and both training passes use the same latent.
        if hasattr(self, "posterior"):
            pooled = self.posterior(pooled, sample=False).mean
        projected = self.projector(pooled)
        if projected.shape != (
            batch_size,
            self.encoder.output_slots,
            hidden_size,
        ):
            raise ValueError("Projected profiles must match the Qwen embedding width")
        prefix = projected.to(dtype=inputs_embeds.dtype)
        combined_embeds = torch.cat((prefix, inputs_embeds), dim=1)
        prefix_mask = torch.ones(
            (batch_size, self.encoder.output_slots),
            device=attention_mask.device,
            dtype=attention_mask.dtype,
        )
        combined_mask = torch.cat((prefix_mask, attention_mask), dim=1)
        combined_positions = combined_mask.long().cumsum(dim=1) - 1
        combined_positions.masked_fill_(~combined_mask.bool(), 0)
        limit = getattr(self.config, "max_position_embeddings", None)
        if limit is not None and int(combined_mask.sum(dim=1).max()) > int(limit):
            raise ValueError("Profile-conditioned sequence exceeds Qwen position limit")

        hidden = super().forward_backbone(
            input_ids=None,
            attention_mask=combined_mask,
            position_ids=combined_positions,
            past_key_values=past_key_values,
            inputs_embeds=combined_embeds,
            use_cache=False if use_cache is None else use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=None,
            **kwargs,
        )
        return hidden[:, self.encoder.output_slots :, :]

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return identity and initialization metadata for conditioned checkpoints."""
        metadata = {
            "checkpoint_type": "profile_conditioned_regen",
            "format_version": 2,
            "base_model_name_or_path": self.base_model_name_or_path,
            "qwen_revision": self.qwen_revision,
            "qwen_attention_mode": "bidirectional",
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "encoder_repository": self.encoder.config.repository,
            "encoder_revision": self.encoder.config.revision,
            "encoder_tokenizer_fingerprint": self.encoder_tokenizer_fingerprint,
            "encoder_kind": self.encoder.kind,
            "encoder_output_slots": self.encoder.output_slots,
            "qformer_topology": (
                {
                    "num_query_tokens": self.encoder.qformer_config.num_query_tokens,
                    "num_attention_heads": self.encoder.qformer_config.num_attention_heads,
                    "intermediate_dim": self.encoder.qformer_config.intermediate_dim,
                    "dropout": self.encoder.qformer_config.dropout,
                    "layer_norm_eps": self.encoder.qformer_config.layer_norm_eps,
                    "depth": 1,
                }
                if self.encoder.kind == "modernbert_qformer"
                else None
            ),
            "projector_topology": {
                "input_dim": self.projector.input_dim,
                "intermediate_dim": self.projector.config.intermediate_dim,
                "output_dim": self.projector.output_dim,
            },
            "target_profile_serialization": self.target_profile_serialization,
            "target_profile_fields": list(self.target_profile_fields),
            "decoder_state": "merged_full" if self.lora_merged else "explicit_lora",
            "lora_topology": {
                "rank": self.decoder_lora_inventory.rank,
                "alpha": self.decoder_lora_inventory.alpha,
                "dropout": self.decoder_lora_inventory.dropout,
                "targets": list(self.decoder_lora_inventory.targets),
                "modules": len(self.decoder_lora_inventory.module_names),
            },
            "trainable_components": list(self.trainable_components),
            "initialization_ancestry": dict(self.initialization_ancestry),
        }
        if hasattr(self, "posterior"):
            metadata.update({"format_version": 3, "conditioning": "posterior_mean",
                             "posterior_topology": dict(self.posterior_topology)})
        return metadata

    def checkpoint_state_dict(self) -> dict[str, Tensor]:
        """Save every non-base component, or all Qwen weights after a dense merge."""
        state = self.state_dict()
        selected = {}
        for name, value in state.items():
            include = (
                name.startswith("encoder.")
                or name.startswith("posterior.")
                or name.startswith("projector.")
                or name.startswith("copy_gate.")
            )
            if self.lora_merged:
                include |= name.startswith("model.") or name.startswith("lm_head.")
            else:
                include |= name.endswith(".lora_A") or name.endswith(".lora_B")
            if include:
                selected[name] = value
        return selected
