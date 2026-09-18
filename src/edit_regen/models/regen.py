"""Profile-conditioned bidirectional ReGen on Qwen3, its unconditioned ablation and text-conditioned variant, and the tokenizer.

One pass, one position per source token. The bidirectional decoder reads
``[profile prefix | document]`` once; the copy gate scores each token's state.
A replacement may be longer than the span it replaces, so CTC needs more
frames than the span has tokens -- but a frame need not be a sequence
position. ``frame_expand`` turns one token state into ``upsample_factor``
frames, and the PAD-blank CTC loss runs over a span's
``upsample_factor * span_length`` frames. Inference is the same pass: gate,
expand each detected span, then CTC-collapse the argmax.

Interleaving PAD slots into the sequence instead would buy nothing here.
Attention is bidirectional, so a slot after token ``i`` attends over exactly
the key/value set token ``i`` does, its input embedding is a constant, and its
only other input is its position -- which is what a per-frame transform of the
token's own state encodes. It would cost a doubled sequence, quadrupled
attention, for states that are read at 6.5% of positions: the rest of the
document is copied, and the slots behind it were computed by every layer and
then discarded. CTC's likelihood already factorizes over frames given the
backbone, so nothing the loss exploits is lost by making them siblings rather
than neighbours.

PAD is both the blank and the padding token, so the objective adds one
``hidden x upsample_factor * hidden`` matrix and no embedding row or output
head.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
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
    assert_fresh_lora,
    inject_qwen_attention_lora,
    merge_qwen_attention_lora,
)
from .losses import LABEL_IGNORE_INDEX, masked_gate_loss, span_ctc_loss
from .profile_encoder import (
    GaussianProfileLatent,
    GaussianProfilePosterior,
    ModernBertProfileEncoder,
)
from .profile_projector import ProfileProjector

COPY_TOKEN = "[COPY]"

# CTC frames per vocabulary projection while decoding, which bounds the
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
    ``kl_loss`` (mean per profile) and ``posterior_std`` are set only when the
    model trains its own posterior, the CTC-VAE reconstruction stage.
    """

    copy_logits: Tensor
    copy_loss: Tensor
    edit_loss: Tensor
    token_loss: Tensor
    counts: Tensor
    target_tokens: int
    kl_loss: Tensor | None = None
    posterior_std: Tensor | None = None


class RegenLMGenerationOutput(NamedTuple):
    """Regenerated token rows and the gate decisions that produced them."""

    sequences: list[list[int]]
    edit_mask: Tensor


def padded_span_bounds(
    positions: Tensor, source_start: int, source_end: int
) -> tuple[int, int]:
    """Map a span in unpadded source coordinates onto padded sequence positions.

    ``positions`` are the row's unmasked columns. The span's CTC frames come
    from expanding these token states, so no factor enters here.
    """
    if not 0 <= source_start < source_end <= positions.numel():
        raise ValueError("Source spans must be nonempty and in bounds")
    return int(positions[source_start]), int(positions[source_end - 1]) + 1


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

    # Set by attach_profile_conditioning. ``upsample_factor`` is how many CTC
    # frames one source token expands into, which bounds how much longer a
    # replacement may be than the span it replaces. PAD is the CTC blank.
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
        vae_config: ProfileVAEConfig | None = None,
    ) -> None:
        """Attach the profile stack before importing its trained initialization.

        ``vae_config`` attaches a fresh diagonal-Gaussian posterior between the
        encoder and the projector: the CTC-VAE reconstruction stage, which
        trains it (``posterior`` in the trainable components) on sampled
        latents with a KL term. Without it a posterior is attached only when
        a variational checkpoint is imported, frozen, and read at its mean.
        """
        if hasattr(self, "encoder"):
            raise RuntimeError("Profile conditioning is already attached")
        if encoder_config.kind != "modernbert":
            raise ValueError("Conditioned ReGen currently requires ModernBERT")
        decoder_lora_config.validate()
        trainable_config.validate()
        if "posterior" in trainable_config.components and vae_config is None:
            raise ValueError(
                "A trainable posterior needs model/vae selected: nothing else "
                "attaches one before the checkpoint is chosen"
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
        self.prior_lora_merged = False
        self.initialization_ancestry: dict[str, object] = {}
        if vae_config is not None:
            vae_config.validate()
            self.posterior = GaussianProfileLatent(self.encoder.output_dim, vae_config).to(
                device=next(self.parameters()).device, dtype=torch.float32
            )
            self.posterior_topology = self.posterior.topology(self.encoder.output_slots)
        self._attach_frame_expansion(upsample_factor, slot_token_id)

    @property
    def posterior_trainable(self) -> bool:
        """Whether this run trains the posterior, and so conditions on samples."""
        return hasattr(self, "posterior") and "posterior" in self.trainable_components

    def _attach_frame_expansion(
        self, upsample_factor: int, slot_token_id: int | None
    ) -> None:
        """Attach the CTC frame expansion: the factor, its matrix, and the blank.

        ``frame_expand`` is initialized to ``upsample_factor`` stacked
        identities plus a small perturbation, so an untrained model reads each
        token's own state once per frame. The perturbation is not decoration:
        exact identities would make a span's frames equal, and while CTC's
        forward-backward does give frame ``t`` a different gradient from frame
        ``t + 1``, starting off the symmetric point costs nothing and removes
        the question.
        """
        if isinstance(upsample_factor, bool) or int(upsample_factor) < 1:
            raise ValueError("upsample_factor must be a positive integer")
        if slot_token_id is None:
            raise ValueError(
                "The CTC objective needs a blank token; PAD is both the batch "
                "padding and the CTC blank"
            )
        if not 0 <= int(slot_token_id) < self.get_output_embeddings().out_features:
            raise ValueError("The blank must be an existing output-vocabulary token")
        self.upsample_factor = int(upsample_factor)
        self.slot_token_id = int(slot_token_id)
        unembedding = self.get_output_embeddings().weight
        width = unembedding.shape[1]
        self.frame_expand = nn.Linear(
            width, self.upsample_factor * width, bias=False,
            device=unembedding.device, dtype=unembedding.dtype,
        )
        with torch.no_grad():
            identities = torch.eye(width).repeat(self.upsample_factor, 1)
            noise = torch.randn(identities.shape) * (0.02 / width**0.5)
            self.frame_expand.weight.copy_((identities + noise).to(unembedding.dtype))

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

    def _require_matching_merged_prior(self, metadata: Mapping) -> None:
        """Refuse a fresh-LoRA checkpoint whose merged base we did not rebuild.

        A ``fresh_loras`` checkpoint stores only the adapters; the decoder they
        were trained against is this model's base plus the prior stage's merged
        LoRA. Nothing in the state dict would reveal a different prior stage, so
        the initialization checkpoint's hash is compared here.
        """
        ancestry = metadata.get("initialization_ancestry")
        expected = (
            ancestry.get("source_sha256") if isinstance(ancestry, Mapping) else None
        )
        actual = self.initialization_ancestry.get("source_sha256")
        if not self.prior_lora_merged or expected is None or expected != actual:
            raise ValueError(
                "This checkpoint was trained on a decoder carrying the prior "
                f"stage's merged LoRA (source_sha256={expected!r}); this model "
                f"carries {actual!r}. Point model.architecture."
                "initialization_ckpt_path at the checkpoint it was merged from."
            )

    def prepare_checkpoint_load(self, metadata: Mapping) -> None:
        """Attach saved conditioning modules before canonical state-key checks."""
        if metadata.get("decoder_state") == "merged_prior_explicit_lora":
            self._require_matching_merged_prior(metadata)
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

    def _restart_decoder_lora(self) -> None:
        """Fold the imported LoRA into the frozen base and inject fresh adapters.

        The prior stage's update becomes part of the weights this stage sits
        on, so the new adapters start from an exact zero update instead of
        inheriting a reconstruction-shaped direction they would have to unlearn
        first. The merged base is not written to the checkpoint: it is
        reproduced at load time by replaying this merge from the recorded
        initialization checkpoint, which is why ``fresh_loras`` needs that
        checkpoint even when a trained one is selected.
        """
        if not self.initialization_ancestry:
            raise RuntimeError(
                "fresh_loras has no prior stage to merge: load a reconstruction "
                "initialization before finalizing trainability"
            )
        imported = self.decoder_lora_inventory
        merge_qwen_attention_lora(self)
        self.decoder_lora_inventory = inject_qwen_attention_lora(
            self,
            rank=imported.rank,
            alpha=imported.alpha,
            dropout=imported.dropout,
            targets=imported.targets,
            # The topology was validated when the imported adapters were
            # injected; the merge cannot have changed it, and the module names
            # below prove it.
            expected_layers=None,
        )
        if self.decoder_lora_inventory.module_names != imported.module_names:
            raise RuntimeError(
                "Re-initialized LoRA does not cover the merged projections"
            )
        assert_fresh_lora(self.decoder_lora_inventory, self)
        self.prior_lora_merged = True
        self.initialization_ancestry["decoder_lora_disposition"] = (
            "merged_into_base_then_reinitialized"
        )

    def finalize_trainability(self) -> None:
        """Optionally merge LoRA, then expose exactly the configured components."""
        components = set(self.trainable_components)
        if "full_decoder" in components:
            # A ReGen with no profile stack never injected LoRA for
            # full_decoder (see ``_attach_stack_free_heads``); there is
            # nothing to merge, only to mark dense.
            if self.decoder_lora_inventory is not None:
                merge_qwen_attention_lora(self)
            self.lora_merged = True
        if "fresh_loras" in components:
            self._restart_decoder_lora()

        self.requires_grad_(False)
        if "encoder" in components:
            self.encoder.requires_grad_(True)
        if "posterior" in components:
            if not hasattr(self, "posterior"):
                raise ValueError("posterior is trainable only with model/vae selected")
            self.posterior.requires_grad_(True)
        if "projector" in components:
            self.projector.requires_grad_(True)
        if "copy_gate" in components:
            self.copy_gate.requires_grad_(True)
        if "frame_expand" in components:
            self.frame_expand.requires_grad_(True)
        if "loras" in components or "fresh_loras" in components:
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
        if hasattr(self, "posterior") and not self.posterior_trainable:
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

    def expand_frames(self, states: Tensor) -> Tensor:
        """Expand ``[n, width]`` token states into ``[n * upsample_factor, width]`` CTC frames.

        Frames stay in token order: token ``i``'s frames occupy
        ``i * upsample_factor`` onward, which is what makes a span's frame
        block contiguous and its capacity proportional to its length.
        """
        return self.frame_expand(states).view(-1, self.frame_expand.in_features)

    def span_bounds(
        self, attention_mask_row: Tensor, source_start: int, source_end: int
    ) -> tuple[int, int]:
        """Map a span in unpadded source coordinates to padded sequence positions."""
        return padded_span_bounds(
            attention_mask_row.nonzero(as_tuple=True)[0],
            source_start,
            source_end,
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
        compute_replacement_loss=True,
        **kwargs,
    ) -> RegenLMOutput | dict[str, Tensor]:
        """One pass: gate on the tokens, CTC on frames expanded from the spans.

        ``compute_replacement_loss=False`` is the detection-only objective: the
        gate is trained and the frames are never read, so the CTC dynamic
        program is skipped rather than run and weighted by zero.
        """
        del kwargs
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        latent, posterior = self.encode_profile(
            encoder_input_ids, encoder_attention_mask, profile_code
        )
        hidden = self.backbone_states(input_ids, attention_mask, latent)
        copy_logits = self.copy_gate(hidden).squeeze(-1)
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
        if compute_replacement_loss:
            token_loss, target_tokens = self.replacement_loss(
                hidden,
                attention_mask,
                edit_spans,
                # A rank with no editable span still needs a graph-connected
                # zero, so every rank reaches the same backward collective.
                zero=copy_logits.sum() * 0.0,
            )
        else:
            token_loss, target_tokens = copy_logits.sum() * 0.0, 0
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
            kl_loss=None if posterior is None else posterior.kl_per_profile.mean(),
            posterior_std=(
                None if posterior is None
                else posterior.standard_deviation.mean().detach()
            ),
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
        coordinates; a span is supervised by the frames its own token states
        expand into, so capacity is ``upsample_factor`` times its length.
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
                start, end = padded_span_bounds(
                    positions,
                    int(span["source_start"]),
                    int(span["source_end"]),
                )
                target = [int(token) for token in span["target_ids"]]
                spans.append((row, start, end, target))
                target_tokens += len(target)
        if not spans:
            # frame_expand is reached only through a span, so a rank whose
            # microbatch has none must connect it by hand: DDP requires every
            # rank to produce a gradient for every trained parameter.
            return zero + self.frame_expand.weight.sum() * 0.0, 0

        total = span_ctc_loss(
            hidden,
            spans,
            self.expand_frames,
            self.get_output_embeddings(),
            self.slot_token_id,
            self.upsample_factor,
        )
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
        """Detect spans, CTC-decode the frames each expands into, and splice.

        Copied IDs are preserved exactly: only detected spans are rewritten.
        """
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
        copy_probabilities = self.copy_gate(hidden).squeeze(-1).sigmoid()
        edit_mask = copy_probabilities.lt(copy_threshold) & valid

        # Plan every detected span on the host first, so the decode is one
        # expansion and projection over all of their states, not one per span.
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
                low, high = padded_span_bounds(positions, start, end)
                frames = (high - low) * self.upsample_factor
                plan.append((start, end, len(columns) * self.upsample_factor, frames))
                rows.extend([row] * (high - low))
                columns.extend(range(low, high))
            plans.append(plan)

        predicted: list[int] = []
        if columns:
            unembedding = self.get_output_embeddings()
            states = hidden[
                torch.tensor(rows, dtype=torch.long, device=hidden.device),
                torch.tensor(columns, dtype=torch.long, device=hidden.device),
            ]
            # Chunk the source states so the transient logit tensor is bounded
            # in frames, which is what the projection actually produces.
            stride = max(1, DECODE_CHUNK_POSITIONS // self.upsample_factor)
            for chunk in states.split(stride):
                predicted.extend(
                    unembedding(self.expand_frames(chunk)).argmax(dim=-1).tolist()
                )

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

    def encode_profile(
        self,
        encoder_input_ids=None,
        encoder_attention_mask=None,
        profile_code=None,
    ) -> tuple[Tensor, GaussianProfilePosterior | None]:
        """Return the conditioning latent, and the posterior when this run trains it.

        ``profile_code`` is always the RAW encoder output; it is transformed
        exactly once here so every caller conditions on the same latent. An
        imported posterior is frozen and read at its mean. A posterior this run
        trains conditions on a sample while training and on its mean otherwise,
        and comes back so the KL term can join the loss.
        """
        if encoder_input_ids is None and profile_code is None:
            raise ValueError(
                "Profile-conditioned ReGen requires encoder_input_ids or profile_code"
            )
        if encoder_input_ids is not None and profile_code is not None:
            raise ValueError("Pass either encoder_input_ids or profile_code, not both")
        if profile_code is not None and profile_code.shape[1:] != (
            self.encoder.output_slots,
            self.encoder.output_dim,
        ):
            raise ValueError(
                "profile_code must be shaped [batch, slots, encoder output width]"
            )
        pooled = (
            self.encoder(encoder_input_ids, encoder_attention_mask)
            if profile_code is None
            else profile_code
        )
        if not hasattr(self, "posterior"):
            return pooled, None
        trainable = self.posterior_trainable
        posterior = self.posterior(pooled, sample=self.training and trainable)
        return posterior.latent, posterior if trainable else None

    def forward_backbone(
        self,
        input_ids=None,
        attention_mask=None,
        encoder_input_ids=None,
        encoder_attention_mask=None,
        profile_code=None,
        **kwargs,
    ) -> Tensor:
        """Prepend a projected target profile to the document; return its token states.

        The result is one state per source token, aligned with ``input_ids``:
        the CTC frames are made from these by :meth:`expand_frames`, not by
        carrying extra positions through the backbone.
        """
        latent, _ = self.encode_profile(
            encoder_input_ids, encoder_attention_mask, profile_code
        )
        return self.backbone_states(input_ids, attention_mask, latent, **kwargs)

    def backbone_states(
        self, input_ids, attention_mask, latent: Tensor, **kwargs
    ) -> Tensor:
        """Run ``[projected latent | document]`` through Qwen; return the token states."""
        if input_ids is None or input_ids.ndim != 2:
            raise ValueError("Profile-conditioned ReGen requires story input_ids shaped [B, T]")
        batch_size, sequence_length = input_ids.shape
        if latent.shape[0] != batch_size:
            raise ValueError("Profile and story batch sizes must match")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        elif attention_mask.shape != (batch_size, sequence_length):
            raise ValueError("Story attention mask must match story inputs")

        inputs_embeds = self.get_input_embeddings()(input_ids)
        projected = self.projector(latent)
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

    def _decoder_state(self) -> str:
        """Name what the saved LoRA branches sit on top of.

        ``merged_prior_explicit_lora`` is not ``explicit_lora``: the frozen base
        under those branches carries the prior stage's merged update, so the two
        are not interchangeable and the identity check must separate them.
        """
        if self.lora_merged:
            return "merged_full"
        return "merged_prior_explicit_lora" if self.prior_lora_merged else "explicit_lora"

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
            "decoder_state": self._decoder_state(),
            "lora_topology": {
                "rank": self.decoder_lora_inventory.rank,
                "alpha": self.decoder_lora_inventory.alpha,
                "dropout": self.decoder_lora_inventory.dropout,
                "targets": list(self.decoder_lora_inventory.targets),
                "modules": len(self.decoder_lora_inventory.module_names),
            },
            "trainable_components": list(self.trainable_components),
            "initialization_ancestry": dict(self.initialization_ancestry),
            "objective": "single-pass-expanded-ctc-v1",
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
                or name.startswith("frame_expand.")
            )
            if self.lora_merged:
                include |= name.startswith("model.") or name.startswith("lm_head.")
            else:
                include |= name.endswith(".lora_A") or name.endswith(".lora_B")
            if include:
                selected[name] = value
        return selected



def _attach_stack_free_heads(
    model: ProfileConditionedQwen3RegenLM,
    *,
    decoder_lora_config: DecoderLoRAConfig | None,
    trainable_config: TrainableComponentsConfig,
    base_model_name_or_path: str,
    qwen_revision: str | None,
    tokenizer_fingerprint: str,
    upsample_factor: int,
    slot_token_id: int | None,
    family: str,
) -> None:
    """Attach the decoder LoRAs and the frame expansion to a ReGen with no profile stack."""
    if hasattr(model, "decoder_lora_inventory"):
        raise RuntimeError("ReGen heads are already attached")
    if decoder_lora_config is not None:
        decoder_lora_config.validate()
    trainable_config.validate()
    needs_stack = {"encoder", "projector", "posterior", "fresh_loras"} & set(
        trainable_config.components
    )
    if needs_stack:
        raise ValueError(
            f"{sorted(needs_stack)} need a profile stack; a {family} ReGen has none"
        )
    if "full_decoder" in set(trainable_config.components):
        # full_decoder trains the dense decoder directly; injecting LoRA only
        # to merge it straight back out before the first step would fold
        # whatever the config's default rank happens to be into the base for
        # no reason, so a ReGen with no profile stack never creates adapters
        # it has no use for.
        model.decoder_lora_inventory = None
    else:
        if decoder_lora_config is None:
            raise ValueError(
                f"A {family} ReGen that does not train full_decoder injects "
                "decoder LoRAs and needs the decoder_lora configuration group"
            )
        model.decoder_lora_inventory = inject_qwen_attention_lora(
            model,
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
    model.base_model_name_or_path = str(base_model_name_or_path)
    model.qwen_revision = qwen_revision
    model.tokenizer_fingerprint = tokenizer_fingerprint
    model.trainable_components = tuple(trainable_config.components)
    model.lora_merged = False
    model.prior_lora_merged = False
    model.initialization_ancestry = {}
    model._attach_frame_expansion(upsample_factor, slot_token_id)


def _decoder_token_states(
    model: ProfileConditionedQwen3RegenLM, input_ids, attention_mask, **kwargs
) -> Tensor:
    """Run one token row through Qwen with the left-padding position convention."""
    if input_ids is None or input_ids.ndim != 2:
        raise ValueError("ReGen requires story input_ids shaped [B, T]")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    elif attention_mask.shape != input_ids.shape:
        raise ValueError("Story attention mask must match story inputs")
    # The same left-padding convention as the conditioned pass, minus the prefix.
    position_ids = attention_mask.long().cumsum(dim=1) - 1
    position_ids.masked_fill_(~attention_mask.bool(), 0)
    limit = getattr(model.config, "max_position_embeddings", None)
    if limit is not None and int(attention_mask.sum(dim=1).max()) > int(limit):
        raise ValueError("Sequence exceeds Qwen position limit")

    kwargs.pop("return_dict", None)
    kwargs.pop("use_cache", None)
    return model.get_decoder()(
        attention_mask=attention_mask,
        position_ids=position_ids,
        inputs_embeds=model.get_input_embeddings()(input_ids),
        use_cache=False,
        return_dict=True,
        **kwargs,
    ).last_hidden_state


def _stack_free_metadata(
    model: ProfileConditionedQwen3RegenLM, checkpoint_type: str
) -> dict[str, object]:
    """Identity metadata of a ReGen without a stack: the conditioned set minus every stack key."""
    inventory = model.decoder_lora_inventory
    return {
        "checkpoint_type": checkpoint_type,
        "format_version": 1,
        "base_model_name_or_path": model.base_model_name_or_path,
        "qwen_revision": model.qwen_revision,
        "qwen_attention_mode": "bidirectional",
        "tokenizer_fingerprint": model.tokenizer_fingerprint,
        "decoder_state": model._decoder_state(),
        "lora_topology": (
            {
                "rank": inventory.rank,
                "alpha": inventory.alpha,
                "dropout": inventory.dropout,
                "targets": list(inventory.targets),
                "modules": len(inventory.module_names),
            }
            if inventory is not None
            else None
        ),
        "trainable_components": list(model.trainable_components),
        "initialization_ancestry": dict(model.initialization_ancestry),
        "objective": "single-pass-expanded-ctc-v1",
        "upsample_factor": int(model.upsample_factor),
        "slot_token_id": model.slot_token_id,
    }


class NonConditionedQwen3RegenLM(ProfileConditionedQwen3RegenLM):
    """The same ReGen heads and objective with no profile stack: an ablation.

    The decoder reads the document alone; there is no encoder, projector or
    posterior, so no projected-profile prefix and nothing to warm start from a
    reconstruction adapter. Without the target profile the replacement head
    can only learn the marginal of the values, so the run measures what
    detection and replacement owe to the conditioning. Everything else --
    LoRAs, copy gate, ``frame_expand``, the PAD-blank CTC, ``generate`` -- is
    inherited unchanged.
    """

    # Every training and evaluation entry point reads this off the model.
    encoder_tokenizer = None

    def attach_regen_heads(
        self,
        *,
        decoder_lora_config: DecoderLoRAConfig | None,
        trainable_config: TrainableComponentsConfig,
        base_model_name_or_path: str,
        qwen_revision: str | None,
        tokenizer_fingerprint: str,
        upsample_factor: int = 2,
        slot_token_id: int | None = None,
    ) -> None:
        """Attach the decoder LoRAs and the frame expansion; no conditioning stack."""
        _attach_stack_free_heads(
            self,
            decoder_lora_config=decoder_lora_config,
            trainable_config=trainable_config,
            base_model_name_or_path=base_model_name_or_path,
            qwen_revision=qwen_revision,
            tokenizer_fingerprint=tokenizer_fingerprint,
            upsample_factor=upsample_factor,
            slot_token_id=slot_token_id,
            family="non-conditioned",
        )

    def attach_profile_conditioning(self, **kwargs) -> None:
        del kwargs
        raise RuntimeError("A non-conditioned ReGen has no profile stack to attach")

    def encode_profile(
        self,
        encoder_input_ids=None,
        encoder_attention_mask=None,
        profile_code=None,
    ) -> tuple[None, None]:
        """There is no latent: refuse profile inputs rather than drop them."""
        if encoder_input_ids is not None or profile_code is not None:
            raise ValueError(
                "Non-conditioned ReGen conditions on nothing; it takes no "
                "encoder_input_ids or profile_code"
            )
        del encoder_attention_mask
        return None, None

    def backbone_states(
        self, input_ids, attention_mask, latent: Tensor | None, **kwargs
    ) -> Tensor:
        """Run the document alone through Qwen; return the token states."""
        if latent is not None:
            raise ValueError("Non-conditioned ReGen takes no profile latent")
        return _decoder_token_states(self, input_ids, attention_mask, **kwargs)

    def prepare_checkpoint_load(self, metadata: Mapping) -> None:
        """Only a non-conditioned checkpoint fits: a conditioned one carries a stack."""
        if metadata.get("checkpoint_type") != "non_conditioned_regen":
            raise ValueError(
                "Non-conditioned ReGen restores only non_conditioned_regen "
                f"checkpoints, not {metadata.get('checkpoint_type')!r}"
            )

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return identity metadata: the conditioned set minus every stack key."""
        return _stack_free_metadata(self, "non_conditioned_regen")


class TextProfileConditionedQwen3RegenLM(ProfileConditionedQwen3RegenLM):
    """ReGen conditioned on the target profile as text inside the sequence.

    Every row is ``[profile tokens, EOS, document tokens, EOS]``: the profile
    is rendered as the 10M pool renders it, tokenized by the decoder's own
    tokenizer, and closed by the row's first EOS. The bidirectional decoder
    reads the whole row, so the document states see the profile as ordinary
    context; the copy gate, its losses, the counts and ``generate`` read only
    the positions after that EOS. Labels are ``-100`` over the profile, and
    ``edit_spans`` stay in document coordinates: the inherited
    ``replacement_loss`` resolves them against the document mask. There is
    no encoder, projector or posterior; the LoRAs, ``copy_gate``,
    ``frame_expand`` and the PAD-blank CTC are the conditioned model's.
    """

    encoder_tokenizer = None
    # The evaluation datasets prepend the drawn profile in decoder tokens.
    profile_prefix = True
    profile_separator_id: int | None = None

    def attach_regen_heads(
        self,
        *,
        decoder_lora_config: DecoderLoRAConfig | None,
        trainable_config: TrainableComponentsConfig,
        base_model_name_or_path: str,
        qwen_revision: str | None,
        tokenizer_fingerprint: str,
        profile_separator_id: int,
        upsample_factor: int = 2,
        slot_token_id: int | None = None,
    ) -> None:
        """Attach the decoder LoRAs and the frame expansion; record the separator."""
        _attach_stack_free_heads(
            self,
            decoder_lora_config=decoder_lora_config,
            trainable_config=trainable_config,
            base_model_name_or_path=base_model_name_or_path,
            qwen_revision=qwen_revision,
            tokenizer_fingerprint=tokenizer_fingerprint,
            upsample_factor=upsample_factor,
            slot_token_id=slot_token_id,
            family="text-conditioned",
        )
        separator = int(profile_separator_id)
        if not 0 <= separator < self.get_output_embeddings().out_features:
            raise ValueError("The profile separator must be an existing token")
        if separator == self.slot_token_id:
            raise ValueError(
                "The profile separator must differ from PAD, which also pads the rows"
            )
        self.profile_separator_id = separator

    def attach_profile_conditioning(self, **kwargs) -> None:
        del kwargs
        raise RuntimeError(
            "A text-conditioned ReGen has no profile stack to attach; the profile "
            "is part of input_ids"
        )

    def encode_profile(
        self,
        encoder_input_ids=None,
        encoder_attention_mask=None,
        profile_code=None,
    ) -> tuple[None, None]:
        """The profile is already in the row: refuse a second one."""
        if encoder_input_ids is not None or profile_code is not None:
            raise ValueError(
                "Text-conditioned ReGen reads the profile from input_ids; it takes "
                "no encoder_input_ids or profile_code"
            )
        del encoder_attention_mask
        return None, None

    def backbone_states(
        self, input_ids, attention_mask, latent: Tensor | None, **kwargs
    ) -> Tensor:
        """Run ``[profile | document]`` through Qwen; return every token's state."""
        if latent is not None:
            raise ValueError("Text-conditioned ReGen takes no profile latent")
        return _decoder_token_states(self, input_ids, attention_mask, **kwargs)

    def document_mask(self, input_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
        """Return the columns after each row's first EOS: the document, its EOS included."""
        if input_ids is None or input_ids.ndim != 2:
            raise ValueError("ReGen requires story input_ids shaped [B, T]")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        elif attention_mask.shape != input_ids.shape:
            raise ValueError("Story attention mask must match story inputs")
        if self.profile_separator_id is None:
            raise RuntimeError("Attach the ReGen heads before reading a batch")
        valid = attention_mask.bool()
        separator = input_ids.eq(self.profile_separator_id) & valid
        if not separator.any(dim=1).all():
            raise ValueError(
                "Every row of a text-conditioned batch must carry a profile closed "
                "by EOS before the document"
            )
        # Zero up to and on the first separator, positive after it; a later EOS
        # (the document's own) counts as document.
        closed = separator.long().cumsum(dim=1) - separator.long()
        document = valid & closed.gt(0)
        if not document.any(dim=1).all():
            raise ValueError("A row has a profile but no document after its EOS")
        return document

    def forward(
        self,
        input_ids,
        attention_mask=None,
        encoder_input_ids=None,
        encoder_attention_mask=None,
        labels=None,
        edit_spans=None,
        profile_code=None,
        compute_replacement_loss=True,
        **kwargs,
    ) -> RegenLMOutput | dict[str, Tensor]:
        """One pass over ``[profile | document]``; gate and CTC on the document alone."""
        del kwargs
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        self.encode_profile(encoder_input_ids, encoder_attention_mask, profile_code)
        document = self.document_mask(input_ids, attention_mask)
        hidden = self.backbone_states(input_ids, attention_mask, None)
        copy_logits = self.copy_gate(hidden).squeeze(-1)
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

        gold_edit = labels.ne(int(copy_token_id)) & labels.ne(LABEL_IGNORE_INDEX) & document
        gold_copy = ~gold_edit & document
        copy_loss = masked_gate_loss(copy_logits, gold_copy, 1.0)
        edit_loss = masked_gate_loss(copy_logits, gold_edit, 0.0)
        if compute_replacement_loss:
            # Spans are in document coordinates, so they resolve against the
            # document mask; the profile columns are context, never targets.
            token_loss, target_tokens = self.replacement_loss(
                hidden, document, edit_spans, zero=copy_logits.sum() * 0.0
            )
        else:
            token_loss, target_tokens = copy_logits.sum() * 0.0, 0
        prediction = copy_logits.sigmoid().lt(0.5) & document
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
        """Detect spans in the document, CTC-decode their frames, splice; return the document.

        The profile is never rewritten or returned: ``sequences`` hold the
        document tokens only, and ``edit_mask`` is false on the profile.
        """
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
        document = self.document_mask(input_ids, attention_mask)
        copy_probabilities = self.copy_gate(hidden).squeeze(-1).sigmoid()
        edit_mask = copy_probabilities.lt(copy_threshold) & document

        mask, ids, edits = document.cpu(), input_ids.cpu(), edit_mask.cpu()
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
                low, high = padded_span_bounds(positions, start, end)
                frames = (high - low) * self.upsample_factor
                plan.append((start, end, len(columns) * self.upsample_factor, frames))
                rows.extend([row] * (high - low))
                columns.extend(range(low, high))
            plans.append(plan)

        predicted: list[int] = []
        if columns:
            unembedding = self.get_output_embeddings()
            states = hidden[
                torch.tensor(rows, dtype=torch.long, device=hidden.device),
                torch.tensor(columns, dtype=torch.long, device=hidden.device),
            ]
            stride = max(1, DECODE_CHUNK_POSITIONS // self.upsample_factor)
            for chunk in states.split(stride):
                predicted.extend(
                    unembedding(self.expand_frames(chunk)).argmax(dim=-1).tolist()
                )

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

    def prepare_checkpoint_load(self, metadata: Mapping) -> None:
        """Only a text-conditioned checkpoint fits; the other two read other rows."""
        if metadata.get("checkpoint_type") != "text_profile_conditioned_regen":
            raise ValueError(
                "Text-conditioned ReGen restores only text_profile_conditioned_regen "
                f"checkpoints, not {metadata.get('checkpoint_type')!r}"
            )

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return identity metadata: the stack-free set plus the row layout."""
        return {
            **_stack_free_metadata(self, "text_profile_conditioned_regen"),
            "profile_separator_id": self.profile_separator_id,
            "input_layout": "text-profile-prefix-v1",
        }
