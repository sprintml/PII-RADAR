"""Profile-conditioned bidirectional ReGen on Qwen3, and its tokenizer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen3ForCausalLM

from src.edit_regen.config import (
    DecoderLoRAConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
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
from .losses import (
    masked_gate_loss,
    prepare_loss_inputs,
    span_ce_loss,
    span_ctc_loss,
    token_cross_entropy,
)
from .profile_encoder import GaussianProfileLatent, ModernBertProfileEncoder
from .profile_projector import ProfileProjector
from .replacement_canvas import make_canvas, pad_rows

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


@dataclass(frozen=True)
class RegenLMOutput:
    """Logits and component losses of the aligned copy/edit forward."""

    logits: Tensor
    copy_logits: Tensor
    copy_loss: Tensor
    edit_loss: Tensor
    token_loss: Tensor


class RegenLMGenerationOutput(NamedTuple):
    """Reconstructed and pre-substitution token sequences from generation."""

    sequences: Tensor
    predicted_ids: Tensor


@dataclass(frozen=True)
class ReplacementRegenOutput:
    """Gate losses plus the two-pass span replacement loss and its counters.

    Shaped for :meth:`ReGenTrainer.compute_loss`, which reads ``copy_loss``,
    ``edit_loss`` and ``token_loss`` by attribute and applies the configured
    coefficients. There is no ``logits`` field: this objective supervises
    output slots on a second canvas pass, not source positions, so no
    story-aligned vocabulary distribution exists.
    """

    copy_logits: Tensor
    copy_loss: Tensor
    edit_loss: Tensor
    token_loss: Tensor
    counts: Tensor
    target_tokens: int
    supervised_tokens: int


class ProfileConditionedQwen3RegenLM(Qwen3ForCausalLM):
    """Bidirectional Qwen3 with ReGen copy/edit heads, conditioned on a profile.

    Projected target-profile slots are prepended to the story embeddings, and
    the story-aligned states feed a copy gate and the shared unembedding.
    """

    # Set by attach_profile_conditioning. ``None`` is the aligned copy/edit CE,
    # so a model built without the replacement settings keeps that objective.
    replacement_objective: str | None = None
    replacement_canvas_slots: int = 64
    replacement_slot_token_id: int | None = None

    def __init__(self, config):
        """Initialize the backbone cooperatively, then attach the copy gate."""
        config.is_causal = False
        super().__init__(config)
        self.copy_gate = nn.Linear(config.hidden_size, 1)
        for module in self.modules():
            if hasattr(module, "is_causal"):
                module.is_causal = False

    def attach_profile_conditioning(
        self,
        *,
        encoder_model: nn.Module,
        encoder_config: ProfileEncoderConfig,
        projector_config: ProfileProjectorConfig,
        decoder_lora_config: DecoderLoRAConfig,
        trainable_config: TrainableComponentsConfig,
        base_model_name_or_path: str,
        qwen_revision: str | None,
        tokenizer_fingerprint: str,
        encoder_tokenizer_fingerprint: str,
        replacement_objective: str | None = None,
        replacement_canvas_slots: int = 64,
        replacement_slot_token_id: int | None = None,
    ) -> None:
        """Attach the profile stack before importing its trained initialization."""
        if hasattr(self, "encoder"):
            raise RuntimeError("Profile conditioning is already attached")
        if encoder_config.kind != "modernbert":
            raise ValueError("Conditioned ReGen currently requires ModernBERT")
        decoder_lora_config.validate()
        trainable_config.validate()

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
        self._attach_replacement_objective(
            replacement_objective,
            replacement_canvas_slots,
            replacement_slot_token_id,
        )

    def _attach_replacement_objective(
        self,
        objective: str | None,
        canvas_slots: int,
        slot_token_id: int | None,
    ) -> None:
        """Record the span-replacement contract, or keep the aligned CE path."""
        if objective is not None and objective not in {"ce", "ctc"}:
            raise ValueError(f"Unknown replacement objective: {objective}")
        if int(canvas_slots) <= 0:
            raise ValueError("replacement_canvas_slots must be positive")
        if objective is not None:
            if slot_token_id is None:
                raise ValueError(
                    "The replacement objective needs a slot token; PAD serves as "
                    "both the CE stop token and the CTC blank"
                )
            if not 0 <= int(slot_token_id) < self.get_output_embeddings().out_features:
                raise ValueError(
                    "The replacement slot token must be an existing "
                    "output-vocabulary token"
                )
        self.replacement_objective = objective
        self.replacement_canvas_slots = int(canvas_slots)
        self.replacement_slot_token_id = (
            None if slot_token_id is None else int(slot_token_id)
        )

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

    def forward(self, *args, edit_spans=None, **kwargs):
        """Dispatch to the aligned CE forward, or to the span-replacement one."""
        if self.replacement_objective is None:
            if edit_spans is not None:
                raise ValueError(
                    "edit_spans require model.architecture.replacement_objective "
                    "to be 'ce' or 'ctc'"
                )
            return self._forward_aligned(*args, **kwargs)
        return self._forward_replacement(*args, edit_spans=edit_spans, **kwargs)

    def _forward_aligned(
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
        """Score aligned copy/edit labels: the backbone, then both heads."""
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

    def _forward_replacement(
        self,
        input_ids,
        attention_mask,
        encoder_input_ids=None,
        encoder_attention_mask=None,
        labels=None,
        edit_spans=None,
        profile_code=None,
        **kwargs,
    ) -> ReplacementRegenOutput | dict[str, Tensor]:
        """Score detection on the source, then replacements on a slot canvas.

        The profile is encoded once and reused for the canvas pass, so the two
        passes cannot disagree and the encoder cost is not doubled.
        """
        del kwargs
        if profile_code is None:
            # Both frozen profile components retain their original
            # deterministic behavior.
            profile_code = self.encoder(encoder_input_ids, encoder_attention_mask)
        hidden = self.forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            profile_code=profile_code,
        )
        copy_logits = self.copy_gate(hidden).squeeze(-1)
        valid = attention_mask.bool()
        if labels is None or edit_spans is None:
            return {"copy_logits": copy_logits}

        gold_edit = labels.ne(int(self.copy_token_id)) & labels.ne(-100) & valid
        gold_copy = ~gold_edit & valid
        # Share the native gate reduction and AMP behavior with aligned CE.
        copy_loss = masked_gate_loss(copy_logits, gold_copy, 1.0)
        edit_loss = masked_gate_loss(copy_logits, gold_edit, 0.0)

        token_loss, target_tokens, supervised_tokens = self.forward_replacement_canvas(
            input_ids=input_ids,
            attention_mask=attention_mask,
            profile_code=profile_code,
            edit_spans=edit_spans,
            # A row with no editable span still needs a graph-connected zero,
            # so every rank reaches the same backward collective.
            zero=copy_logits.sum() * 0.0,
        )
        prediction = copy_logits.sigmoid().lt(0.5) & valid
        counts = torch.stack((
            (prediction & gold_edit).sum(),
            (prediction & gold_copy).sum(),
            (~prediction & gold_edit).sum(),
            (~prediction & gold_copy).sum(),
        ))
        return ReplacementRegenOutput(
            copy_logits=copy_logits,
            copy_loss=copy_loss,
            edit_loss=edit_loss,
            token_loss=token_loss,
            counts=counts.detach(),
            target_tokens=target_tokens,
            supervised_tokens=supervised_tokens,
        )

    def forward_replacement_canvas(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        profile_code: Tensor,
        edit_spans: Sequence[Sequence[Mapping[str, object]]],
        zero: Tensor | None = None,
    ) -> tuple[Tensor, int, int]:
        """Return the per-span replacement loss and its token counters.

        No gate logic: the caller owns detection. The canvas is built from
        source coordinates alone, so the slot count never reveals a target
        length; targets are read only to supervise the slots afterwards.
        """
        if self.replacement_objective is None:
            raise ValueError(
                "forward_replacement_canvas requires a replacement objective"
            )
        if zero is None:
            zero = profile_code.sum() * 0.0
        valid = attention_mask.bool()
        canvas_rows, all_intervals, active_rows = [], [], []
        for row, spans in enumerate(edit_spans):
            if not spans:
                continue
            source = input_ids[row][valid[row]].tolist()
            canvas, intervals = make_canvas(
                source,
                spans,
                canvas_slots=self.replacement_canvas_slots,
                slot_token_id=self.replacement_slot_token_id,
            )
            canvas_rows.append(canvas)
            all_intervals.append(intervals)
            active_rows.append(row)
        if not active_rows:
            return zero, 0, 0

        objective = self.replacement_objective
        loss_function = span_ce_loss if objective == "ce" else span_ctc_loss
        canvas_ids, canvas_mask = pad_rows(
            canvas_rows, self.replacement_slot_token_id, input_ids.device
        )
        canvas_hidden = self.forward_backbone(
            input_ids=canvas_ids,
            attention_mask=canvas_mask,
            profile_code=profile_code[active_rows],
        )
        total = zero
        target_tokens = 0
        supervised_tokens = 0
        for row, original_row in enumerate(active_rows):
            spans = edit_spans[original_row]
            for (start, end), span in zip(all_intervals[row], spans, strict=True):
                target = list(span["target_ids"])

                # Recompute the large vocabulary projection in backward, rather
                # than keeping one [slots, vocab] float32 tensor per entity.
                def loss_fn(states, target=target):
                    return loss_function(
                        states,
                        target,
                        self.get_output_embeddings(),
                        self.replacement_slot_token_id,
                    )

                total = total + checkpoint(
                    loss_fn,
                    canvas_hidden[row, start:end],
                    use_reentrant=False,
                )
                target_tokens += len(target)
                supervised_tokens += len(target) + (objective == "ce")
        return total / supervised_tokens, target_tokens, supervised_tokens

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
            raise ValueError("ReGen generation requires a copy_token_id.")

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

        # Qwen3's decoder up to, but not including, the output heads.
        kwargs.pop("return_dict", None)
        hidden = self.get_decoder()(
            attention_mask=combined_mask,
            position_ids=combined_positions,
            past_key_values=past_key_values,
            inputs_embeds=combined_embeds,
            use_cache=False if use_cache is None else use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        ).last_hidden_state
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
