"""Profile-conditioned bidirectional ReGen on Qwen3, and its tokenizer.

One pass. The document is upsampled by ``upsample_factor``: every source token
is followed by ``upsample_factor - 1`` PAD slots, and the bidirectional decoder
reads ``[profile prefix | upsampled document]`` once. The copy gate scores the
state at each token's own position. Each edited span's replacement is read
from all of its positions, the tokens and their slots, with a PAD-blank CTC
loss, so a replacement may be up to ``upsample_factor`` times the length of
the span it replaces. Inference is the same pass: gate, then CTC-collapse the
argmax over each detected span. PAD is both the slot filler and the CTC blank,
so the objective adds no parameter, embedding row, or output head.
"""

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
from .losses import LABEL_IGNORE_INDEX, masked_gate_loss, span_ctc_loss
from .profile_encoder import GaussianProfileLatent, ModernBertProfileEncoder
from .profile_projector import ProfileProjector

COPY_TOKEN = "[COPY]"

# Positions per vocabulary projection while decoding, which bounds the
# transient logit tensor on a document with very many detected spans.
DECODE_CHUNK_POSITIONS = 1024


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
    """Gate logits, the three component losses, and the gate confusion.

    Shaped for :meth:`ReGenTrainer.compute_loss`, which reads ``copy_loss``,
    ``edit_loss`` and ``token_loss`` by attribute and applies the configured
    coefficients. ``copy_logits`` are in source-token coordinates; ``counts``
    is ``[true edit, false edit, missed edit, true copy]`` at threshold 0.5.
    """

    copy_logits: Tensor
    copy_loss: Tensor
    edit_loss: Tensor
    token_loss: Tensor
    counts: Tensor
    target_tokens: int


class RegenLMGenerationOutput(NamedTuple):
    """Regenerated token rows and the gate decisions that produced them."""

    sequences: list[list[int]]
    edit_mask: Tensor


def upsampled_span_bounds(
    positions: Tensor, source_start: int, source_end: int, factor: int
) -> tuple[int, int]:
    """Map a span in unpadded source coordinates onto upsampled padded positions."""
    if not 0 <= source_start < source_end <= positions.numel():
        raise ValueError("Source spans must be nonempty and in bounds")
    return (
        int(positions[source_start]) * factor,
        (int(positions[source_end - 1]) + 1) * factor,
    )


def collapse_ctc(ids: Sequence[int], blank_token_id: int) -> list[int]:
    """Collapse repeated tokens, then drop blanks: the standard CTC decoder."""
    result, previous = [], None
    for value in ids:
        value = int(value)
        if value != previous and value != blank_token_id:
            result.append(value)
        previous = value
    return result


def contiguous_spans(mask: Sequence[bool]) -> list[tuple[int, int]]:
    """Return half-open ``(start, end)`` runs of true positions."""
    result, start = [], None
    for index, edit in enumerate([*mask, False]):
        if edit and start is None:
            start = index
        elif not edit and start is not None:
            result.append((start, index))
            start = None
    return result


class ProfileConditionedQwen3RegenLM(Qwen3ForCausalLM):
    """Bidirectional Qwen3 with ReGen copy/edit heads, conditioned on a profile.

    Projected target-profile slots are prepended to the story embeddings, and
    the story-aligned states feed a copy gate and the shared unembedding.
    """

    # Set by attach_profile_conditioning. PAD fills the ``upsample_factor - 1``
    # slots after every token and is the CTC blank.
    upsample_factor: int = 2
    slot_token_id: int | None = None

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
        upsample_factor: int = 2,
        slot_token_id: int | None = None,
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
        self._attach_upsampling(upsample_factor, slot_token_id)

    def _attach_upsampling(self, upsample_factor: int, slot_token_id: int | None) -> None:
        """Record the upsampling contract: the factor and the PAD slot/blank token."""
        if isinstance(upsample_factor, bool) or int(upsample_factor) < 1:
            raise ValueError("upsample_factor must be a positive integer")
        if slot_token_id is None:
            raise ValueError(
                "The CTC objective needs a slot token; PAD is both the upsampling "
                "filler and the CTC blank"
            )
        if not 0 <= int(slot_token_id) < self.get_output_embeddings().out_features:
            raise ValueError("The slot token must be an existing output-vocabulary token")
        self.upsample_factor = int(upsample_factor)
        self.slot_token_id = int(slot_token_id)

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

    def upsample(self, input_ids: Tensor, attention_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Follow every token with ``upsample_factor - 1`` visible PAD slots.

        Token ``i`` lands at position ``i * upsample_factor``; batch padding
        stays invisible because its mask is repeated along with it.
        """
        factor = self.upsample_factor
        ids = input_ids.repeat_interleave(factor, dim=1)
        mask = attention_mask.repeat_interleave(factor, dim=1)
        if factor > 1:
            slots = torch.arange(ids.shape[1], device=ids.device) % factor != 0
            ids[:, slots] = int(self.slot_token_id)
        return ids, mask

    def token_states(self, hidden: Tensor) -> Tensor:
        """Select each source token's own state from the upsampled states."""
        return hidden[:, :: self.upsample_factor]

    def span_bounds(
        self, attention_mask_row: Tensor, source_start: int, source_end: int
    ) -> tuple[int, int]:
        """Map a span in unpadded source coordinates to upsampled padded positions."""
        return upsampled_span_bounds(
            attention_mask_row.nonzero(as_tuple=True)[0],
            source_start,
            source_end,
            self.upsample_factor,
        )

    def forward(
        self,
        input_ids,
        attention_mask=None,
        encoder_input_ids=None,
        encoder_attention_mask=None,
        labels=None,
        edit_spans=None,
        profile_code=None,
        **kwargs,
    ) -> RegenLMOutput | dict[str, Tensor]:
        """One upsampled pass: gate on the tokens, CTC on the spans."""
        del kwargs
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        hidden = self.forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_input_ids=encoder_input_ids,
            encoder_attention_mask=encoder_attention_mask,
            profile_code=profile_code,
        )
        copy_logits = self.copy_gate(self.token_states(hidden)).squeeze(-1)
        if labels is None:
            return {"copy_logits": copy_logits}
        if edit_spans is None:
            raise ValueError(
                "Training needs edit_spans beside the labels; a detection benchmark "
                "carries neither replacement targets nor a training loss"
            )
        copy_token_id = getattr(self, "copy_token_id", None)
        if copy_token_id is None:
            raise ValueError("ReGen training requires model.copy_token_id")

        valid = attention_mask.bool()
        gold_edit = labels.ne(int(copy_token_id)) & labels.ne(LABEL_IGNORE_INDEX) & valid
        gold_copy = ~gold_edit & valid
        copy_loss = masked_gate_loss(copy_logits, gold_copy, 1.0)
        edit_loss = masked_gate_loss(copy_logits, gold_edit, 0.0)
        token_loss, target_tokens = self.replacement_loss(
            hidden,
            attention_mask,
            edit_spans,
            # A rank with no editable span still needs a graph-connected zero,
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
        return RegenLMOutput(
            copy_logits=copy_logits,
            copy_loss=copy_loss,
            edit_loss=edit_loss,
            token_loss=token_loss,
            counts=counts.detach(),
            target_tokens=target_tokens,
        )

    def replacement_loss(
        self,
        hidden: Tensor,
        attention_mask: Tensor,
        edit_spans: Sequence[Sequence[Mapping[str, object]]],
        zero: Tensor | None = None,
    ) -> tuple[Tensor, int]:
        """Return the mean-per-target-token CTC loss over every span, and that count.

        No gate logic: the caller owns detection. Spans are read in source
        coordinates; the states supervising a span are its tokens' positions
        and their slots, so capacity is ``upsample_factor`` times its length.
        Bounds are resolved against a host copy of the mask, so a batch of
        spans costs one device synchronization rather than two per span.
        """
        if zero is None:
            zero = hidden.sum() * 0.0
        spans: list[tuple[int, int, int, list[int]]] = []
        target_tokens = 0
        mask = attention_mask.cpu()
        for row, row_spans in enumerate(edit_spans):
            positions = mask[row].nonzero(as_tuple=True)[0]
            for span in row_spans:
                start, end = upsampled_span_bounds(
                    positions,
                    int(span["source_start"]),
                    int(span["source_end"]),
                    self.upsample_factor,
                )
                target = [int(token) for token in span["target_ids"]]
                spans.append((row, start, end, target))
                target_tokens += len(target)
        if not spans:
            return zero, 0

        unembedding = self.get_output_embeddings()

        # Recompute the large vocabulary projection in backward, rather than
        # keeping one [slots, vocabulary] float32 tensor alive for the batch.
        def loss_fn(states):
            return span_ctc_loss(states, spans, unembedding, self.slot_token_id)

        total = checkpoint(loss_fn, hidden, use_reentrant=False)
        return zero + total / target_tokens, target_tokens

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        encoder_input_ids: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        profile_code: Tensor | None = None,
        copy_threshold: float = 0.5,
        **kwargs,
    ) -> RegenLMGenerationOutput:
        """Detect spans, CTC-decode each one, and splice; copied IDs are preserved."""
        del kwargs
        if input_ids.ndim != 2:
            raise ValueError("Expected input IDs shaped [B, T].")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("The attention mask and input IDs must have matching shapes.")
        if not 0.0 <= copy_threshold <= 1.0:
            raise ValueError("The copy threshold must be between 0 and 1.")

        hidden = self.forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_input_ids=encoder_input_ids,
            encoder_attention_mask=encoder_attention_mask,
            profile_code=profile_code,
        )
        valid = attention_mask.bool()
        copy_probabilities = self.copy_gate(self.token_states(hidden)).squeeze(-1).sigmoid()
        edit_mask = copy_probabilities.lt(copy_threshold) & valid

        # Plan every detected span on the host first, so the decode is one
        # projection over all of their slots rather than one per span.
        mask, ids, edits = attention_mask.bool().cpu(), input_ids.cpu(), edit_mask.cpu()
        rows: list[int] = []
        columns: list[int] = []
        sources: list[list[int]] = []
        plans: list[list[tuple[int, int, int, int]]] = []
        for row in range(input_ids.shape[0]):
            keep = mask[row]
            positions = keep.nonzero(as_tuple=True)[0]
            sources.append(ids[row][keep].tolist())
            plan = []
            for start, end in contiguous_spans(edits[row][keep].tolist()):
                low, high = upsampled_span_bounds(
                    positions, start, end, self.upsample_factor
                )
                plan.append((start, end, len(columns), high - low))
                rows.extend([row] * (high - low))
                columns.extend(range(low, high))
            plans.append(plan)

        predicted: list[int] = []
        if columns:
            unembedding = self.get_output_embeddings()
            slots = hidden[
                torch.tensor(rows, dtype=torch.long, device=hidden.device),
                torch.tensor(columns, dtype=torch.long, device=hidden.device),
            ]
            for chunk in slots.split(DECODE_CHUNK_POSITIONS):
                predicted.extend(unembedding(chunk).argmax(dim=-1).tolist())

        sequences = []
        for source, plan in zip(sources, plans, strict=True):
            result, cursor = [], 0
            for start, end, offset, count in plan:
                result.extend(source[cursor:start])
                result.extend(
                    collapse_ctc(predicted[offset : offset + count], self.slot_token_id)
                )
                cursor = end
            result.extend(source[cursor:])
            sequences.append(result)
        return RegenLMGenerationOutput(sequences=sequences, edit_mask=edit_mask)

    def forward_backbone(
        self,
        input_ids=None,
        attention_mask=None,
        encoder_input_ids=None,
        encoder_attention_mask=None,
        profile_code=None,
        **kwargs,
    ) -> Tensor:
        """Prepend a projected target profile to the upsampled document; return its states.

        The result has ``upsample_factor`` positions per source token: token
        ``i`` at ``i * upsample_factor`` (see :meth:`token_states`), its slots
        right after it.
        """
        if encoder_input_ids is None and profile_code is None:
            raise ValueError(
                "Profile-conditioned ReGen requires encoder_input_ids or profile_code"
            )
        if encoder_input_ids is not None and profile_code is not None:
            raise ValueError("Pass either encoder_input_ids or profile_code, not both")
        if input_ids is None or input_ids.ndim != 2:
            raise ValueError("Profile-conditioned ReGen requires story input_ids shaped [B, T]")
        batch_size, sequence_length = input_ids.shape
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
            attention_mask = torch.ones_like(input_ids)
        elif attention_mask.shape != (batch_size, sequence_length):
            raise ValueError("Story attention mask must match story inputs")

        upsampled_ids, upsampled_mask = self.upsample(input_ids, attention_mask)
        inputs_embeds = self.get_input_embeddings()(upsampled_ids)
        pooled = (
            self.encoder(encoder_input_ids, encoder_attention_mask)
            if profile_code is None
            else profile_code
        )
        # profile_code is always the RAW encoder output. Transform it exactly
        # once here so every caller conditions on the same latent.
        if hasattr(self, "posterior"):
            pooled = self.posterior(pooled, sample=False).mean
        projected = self.projector(pooled)
        if projected.shape != (
            batch_size,
            self.encoder.output_slots,
            inputs_embeds.shape[-1],
        ):
            raise ValueError("Projected profiles must match the Qwen embedding width")
        prefix = projected.to(dtype=inputs_embeds.dtype)
        combined_embeds = torch.cat((prefix, inputs_embeds), dim=1)
        prefix_mask = torch.ones(
            (batch_size, self.encoder.output_slots),
            device=upsampled_mask.device,
            dtype=upsampled_mask.dtype,
        )
        combined_mask = torch.cat((prefix_mask, upsampled_mask), dim=1)
        combined_positions = combined_mask.long().cumsum(dim=1) - 1
        combined_positions.masked_fill_(~combined_mask.bool(), 0)
        limit = getattr(self.config, "max_position_embeddings", None)
        if limit is not None and int(combined_mask.sum(dim=1).max()) > int(limit):
            raise ValueError("Profile-conditioned sequence exceeds Qwen position limit")

        # Qwen3's decoder up to, but not including, the output heads.
        kwargs.pop("return_dict", None)
        kwargs.pop("use_cache", None)
        hidden = self.get_decoder()(
            attention_mask=combined_mask,
            position_ids=combined_positions,
            inputs_embeds=combined_embeds,
            use_cache=False,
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
            "objective": "single-pass-upsampled-ctc-v1",
            "upsample_factor": int(self.upsample_factor),
            "slot_token_id": self.slot_token_id,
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
