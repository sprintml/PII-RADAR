"""Bidirectional ReGen on Qwen3: the text-conditioned editor, its unconditioned ablation, and the tokenizer.

One pass, one position per source token. The bidirectional decoder reads the
row once; the copy gate scores each token's state. A replacement may be longer
than the span it replaces, so CTC needs more frames than the span has tokens
-- but a frame need not be a sequence position. ``frame_expand`` turns one
token state into ``upsample_factor`` frames, and the PAD-blank CTC loss runs
over a span's ``upsample_factor * span_length`` frames. Inference is the same
pass: gate, expand each detected span, then CTC-collapse the argmax.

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

The conditioning is the target profile as text: :class:`TextProfileConditionedQwen3RegenLM`
reads ``[profile tokens, EOS, document tokens, EOS]`` and scores the document
alone. :class:`NonConditionedQwen3RegenLM` reads the document alone, the
ablation that measures what detection and replacement owe to the profile.

Two more ablations are settings of the same classes rather than classes of
their own: ``attention_mode="causal"`` gives the decoder back its stock causal
mask, and ``replacement_objective="left_to_right_ce"`` reads a span's frames
as its replacement written from the first frame on and stopped by PAD, trained
with cross entropy, instead of with CTC (:data:`REPLACEMENT_OBJECTIVES`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from transformers import AutoTokenizer, Qwen3ForCausalLM

from src.edit_regen.config import DecoderLoRAConfig, TrainableComponentsConfig

from .lora import (
    LoRAInventory,
    inject_qwen_attention_lora,
    merge_qwen_attention_lora,
)
from .losses import (
    LABEL_IGNORE_INDEX,
    masked_gate_loss,
    span_ctc_loss,
    span_left_to_right_ce_loss,
)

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


def read_left_to_right(ids: Sequence[int], stop_token_id: int) -> list[int]:
    """Every token before the first stop: the left-to-right decoder.

    Repeats are kept, since nothing in this reading marks one off as an
    alignment artefact; the frames after the stop were never supervised.
    """
    result = []
    for value in ids:
        value = int(value)
        if value == stop_token_id:
            break
        result.append(value)
    return result


@dataclass(frozen=True)
class ReplacementObjective:
    """How a span's frames are trained against its replacement and read back.

    ``checkpoint_name`` is what a checkpoint records as its ``objective``, an
    identity key, so a model never restores weights trained under the other
    reading. ``loss`` takes ``(hidden, spans, expand, unembedding, pad,
    frames_per_token)`` and returns the batch's summed negative
    log-likelihood; ``log_name`` is the training-log key its per-token mean
    is reported under.
    """

    checkpoint_name: str
    loss: Callable[..., Tensor]
    read: Callable[[Sequence[int], int], list[int]]
    log_name: str


REPLACEMENT_OBJECTIVES: dict[str, ReplacementObjective] = {
    # PAD-blank CTC over all of a span's frames, read back by collapsing.
    "ctc": ReplacementObjective(
        "single-pass-expanded-ctc-v1", span_ctc_loss, collapse_ctc, "ctc_loss"
    ),
    # The replacement from the span's first frame on, PAD as its stop.
    "left_to_right_ce": ReplacementObjective(
        "single-pass-expanded-left-to-right-ce-v1",
        span_left_to_right_ce_loss,
        read_left_to_right,
        "ce_loss",
    ),
}
ATTENTION_MODES = ("bidirectional", "causal")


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



class Qwen3RegenLM(Qwen3ForCausalLM):
    """Bidirectional Qwen3 with the ReGen copy gate and CTC frame expansion.

    The decoder reads one token row and every scored position feeds the copy
    gate and, through ``frame_expand``, the shared unembedding. Subclasses say
    which positions are scored (:meth:`scored_mask`) and which checkpoint type
    they save and restore; everything else -- the LoRAs, the heads, the
    PAD-blank CTC, ``generate`` -- lives here.
    """

    # Set by attach_regen_heads. ``upsample_factor`` is how many CTC frames one
    # source token expands into, which bounds how much longer a replacement may
    # be than the span it replaces. PAD is the CTC blank, and the stop of the
    # left-to-right reading.
    upsample_factor: int = 2
    slot_token_id: int | None = None
    replacement_objective: str = "ctc"
    attention_mode: str = "bidirectional"
    # The evaluation datasets read this off the model: whether the drawn
    # profile is prepended to the document in decoder tokens.
    profile_prefix = False
    checkpoint_type: str

    def __init__(self, config):
        """Initialize the backbone cooperatively, then attach the copy gate."""
        config.is_causal = False
        super().__init__(config)
        self.copy_gate = nn.Linear(config.hidden_size, 1)
        self._set_attention_mode("bidirectional")

    def _set_attention_mode(self, attention_mode: str) -> None:
        """Let every position see the whole row, or only what precedes it.

        The decoder builds its mask from ``config.is_causal``, and each
        attention module hands its own ``is_causal`` to SDPA whenever the mask
        is skipped, so both are set: either one left behind would make the
        other's mode leak or truncate context on some batches.
        """
        if attention_mode not in ATTENTION_MODES:
            raise ValueError(f"attention_mode must be one of {ATTENTION_MODES}")
        causal = attention_mode == "causal"
        self.config.is_causal = causal
        for module in self.modules():
            if hasattr(module, "is_causal"):
                module.is_causal = causal
        self.attention_mode = attention_mode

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
        attention_mode: str = "bidirectional",
        replacement_objective: str = "ctc",
    ) -> None:
        """Attach the decoder LoRAs and the frame expansion; set the attention mask."""
        if hasattr(self, "decoder_lora_inventory"):
            raise RuntimeError("ReGen heads are already attached")
        self._set_attention_mode(attention_mode)
        if decoder_lora_config is not None:
            decoder_lora_config.validate()
        trainable_config.validate()
        if "full_decoder" in set(trainable_config.components):
            # full_decoder trains the dense decoder directly; injecting LoRA only
            # to merge it straight back out before the first step would fold
            # whatever the config's default rank happens to be into the base for
            # no reason, so the model never creates adapters it has no use for.
            self.decoder_lora_inventory: LoRAInventory | None = None
        else:
            if decoder_lora_config is None:
                raise ValueError(
                    f"A {type(self).__name__} that does not train full_decoder "
                    "injects decoder LoRAs and needs the decoder_lora configuration group"
                )
            self.decoder_lora_inventory = inject_qwen_attention_lora(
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
        self.trainable_components = tuple(trainable_config.components)
        self.lora_merged = False
        self.prior_lora_merged = False
        self.initialization_ancestry: dict[str, object] = {}
        self._attach_frame_expansion(upsample_factor, slot_token_id, replacement_objective)

    def _attach_frame_expansion(
        self,
        upsample_factor: int,
        slot_token_id: int | None,
        replacement_objective: str = "ctc",
    ) -> None:
        """Attach the frames: the factor, the expansion, PAD, and how they are read.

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
        if replacement_objective not in REPLACEMENT_OBJECTIVES:
            raise ValueError(
                f"replacement_objective must be one of {sorted(REPLACEMENT_OBJECTIVES)}"
            )
        if slot_token_id is None:
            raise ValueError(
                "The CTC objective needs a blank token; PAD is both the batch "
                "padding and the CTC blank"
            )
        if not 0 <= int(slot_token_id) < self.get_output_embeddings().out_features:
            raise ValueError("The blank must be an existing output-vocabulary token")
        self.upsample_factor = int(upsample_factor)
        self.slot_token_id = int(slot_token_id)
        self.replacement_objective = replacement_objective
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

    def finalize_trainability(self) -> None:
        """Optionally merge LoRA, then expose exactly the configured components."""
        components = set(self.trainable_components)
        if "full_decoder" in components:
            # A ReGen never injects LoRA for full_decoder (see
            # ``attach_regen_heads``); there is nothing to merge, only to mark
            # dense.
            if self.decoder_lora_inventory is not None:
                merge_qwen_attention_lora(self)
            self.lora_merged = True

        self.requires_grad_(False)
        if "copy_gate" in components:
            self.copy_gate.requires_grad_(True)
        if "frame_expand" in components:
            self.frame_expand.requires_grad_(True)
        if "loras" in components:
            for name, parameter in self.named_parameters():
                if name.endswith(".lora_A") or name.endswith(".lora_B"):
                    parameter.requires_grad_(True)
        if "full_decoder" in components:
            self.model.requires_grad_(True)
            output = self.get_output_embeddings()
            output.requires_grad_(True)
        self.train(self.training)

    def expand_frames(self, states: Tensor) -> Tensor:
        """Expand ``[n, width]`` token states into ``[n * upsample_factor, width]`` CTC frames.

        Frames stay in token order: token ``i``'s frames occupy
        ``i * upsample_factor`` onward, which is what makes a span's frame
        block contiguous and its capacity proportional to its length.
        """
        return self.frame_expand(states).view(-1, self.frame_expand.in_features)

    @property
    def objective(self) -> ReplacementObjective:
        """The objective a span's frames are trained and read under."""
        return REPLACEMENT_OBJECTIVES[self.replacement_objective]

    def decode_frames(self, ids: Sequence[int]) -> list[int]:
        """Read one span's per-frame argmax back into its replacement."""
        return self.objective.read(ids, self.slot_token_id)

    def span_bounds(
        self, attention_mask_row: Tensor, source_start: int, source_end: int
    ) -> tuple[int, int]:
        """Map a span in unpadded source coordinates to padded sequence positions."""
        return padded_span_bounds(
            attention_mask_row.nonzero(as_tuple=True)[0],
            source_start,
            source_end,
        )

    def scored_mask(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """The positions the gate, its losses, the counts and ``generate`` read.

        The whole row, here: every valid token is document.
        """
        if input_ids is None or input_ids.ndim != 2:
            raise ValueError("ReGen requires story input_ids shaped [B, T]")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("Story attention mask must match story inputs")
        return attention_mask.bool()

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        edit_spans=None,
        compute_replacement_loss=True,
        **kwargs,
    ) -> RegenLMOutput | dict[str, Tensor]:
        """One pass: gate on the scored tokens, CTC on frames expanded from the spans.

        ``compute_replacement_loss=False`` is the detection-only objective: the
        gate is trained and the frames are never read, so the CTC dynamic
        program is skipped rather than run and weighted by zero.
        """
        del kwargs
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        scored = self.scored_mask(input_ids, attention_mask)
        hidden = self.forward_backbone(input_ids=input_ids, attention_mask=attention_mask)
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

        gold_edit = labels.ne(int(copy_token_id)) & labels.ne(LABEL_IGNORE_INDEX) & scored
        gold_copy = ~gold_edit & scored
        copy_loss = masked_gate_loss(copy_logits, gold_copy, 1.0)
        edit_loss = masked_gate_loss(copy_logits, gold_edit, 0.0)
        if compute_replacement_loss:
            # Spans are in scored coordinates, so they resolve against the
            # scored mask; anything before it is context, never a target.
            token_loss, target_tokens = self.replacement_loss(
                hidden,
                scored,
                edit_spans,
                # A rank with no editable span still needs a graph-connected
                # zero, so every rank reaches the same backward collective.
                zero=copy_logits.sum() * 0.0,
            )
        else:
            token_loss, target_tokens = copy_logits.sum() * 0.0, 0
        prediction = copy_logits.sigmoid().lt(0.5) & scored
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
        """Return the replacement loss per target token over every span, and that count.

        No gate logic: the caller owns detection. Spans are read in source
        coordinates; a span is supervised by the frames its own token states
        expand into, so capacity is ``upsample_factor`` times its length.
        Bounds are resolved against a host copy of the mask, so a batch of
        spans costs one device synchronization rather than two per span. The
        objective decides how the frames are scored; either one returns a
        summed negative log-likelihood, so both are reported per target token.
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

        total = self.objective.loss(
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
        copy_threshold: float = 0.5,
        **kwargs,
    ) -> RegenLMGenerationOutput:
        """Detect spans, decode the frames each expands into, and splice.

        Copied IDs are preserved exactly: only detected spans are rewritten.
        ``sequences`` hold the scored tokens only, and ``edit_mask`` is false
        outside them. A span's frames are read by the training objective:
        CTC-collapsed, or left to right up to the first PAD.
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

        hidden = self.forward_backbone(input_ids=input_ids, attention_mask=attention_mask)
        scored = self.scored_mask(input_ids, attention_mask)
        copy_probabilities = self.copy_gate(hidden).squeeze(-1).sigmoid()
        edit_mask = copy_probabilities.lt(copy_threshold) & scored

        # Plan every detected span on the host first, so the decode is one
        # expansion and projection over all of their states, not one per span.
        mask, ids, edits = scored.cpu(), input_ids.cpu(), edit_mask.cpu()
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
                result.extend(self.decode_frames(predicted[offset : offset + count]))
                cursor = end
            result.extend(source[cursor:])
            sequences.append(result)
        return RegenLMGenerationOutput(sequences=sequences, edit_mask=edit_mask)


    def forward_backbone(self, input_ids=None, attention_mask=None, **kwargs) -> Tensor:
        """Run one token row through Qwen; return every token's state.

        The result is one state per token, aligned with ``input_ids``: the CTC
        frames are made from these by :meth:`expand_frames`, not by carrying
        extra positions through the backbone.
        """
        if input_ids is None or input_ids.ndim != 2:
            raise ValueError("ReGen requires story input_ids shaped [B, T]")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        elif attention_mask.shape != input_ids.shape:
            raise ValueError("Story attention mask must match story inputs")
        # Left padding: positions count valid tokens from the row's first one.
        position_ids = attention_mask.long().cumsum(dim=1) - 1
        position_ids.masked_fill_(~attention_mask.bool(), 0)
        limit = getattr(self.config, "max_position_embeddings", None)
        if limit is not None and int(attention_mask.sum(dim=1).max()) > int(limit):
            raise ValueError("Sequence exceeds Qwen position limit")

        kwargs.pop("return_dict", None)
        kwargs.pop("use_cache", None)
        return self.get_decoder()(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=self.get_input_embeddings()(input_ids),
            use_cache=False,
            return_dict=True,
            **kwargs,
        ).last_hidden_state

    def _decoder_state(self) -> str:
        """Name what the saved LoRA branches sit on top of.

        ``merged_prior_explicit_lora`` is not ``explicit_lora``: the frozen base
        under those branches carries the prior stage's merged update, so the two
        are not interchangeable and the identity check must separate them.
        """
        if self.lora_merged:
            return "merged_full"
        return "merged_prior_explicit_lora" if self.prior_lora_merged else "explicit_lora"

    def prepare_checkpoint_load(self, metadata: Mapping) -> None:
        """Only this class's own checkpoint type fits; the others read other rows."""
        if metadata.get("checkpoint_type") != self.checkpoint_type:
            raise ValueError(
                f"{type(self).__name__} restores only {self.checkpoint_type} "
                f"checkpoints, not {metadata.get('checkpoint_type')!r}"
            )

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return identity and initialization metadata for the checkpoint envelope."""
        inventory = self.decoder_lora_inventory
        return {
            "checkpoint_type": self.checkpoint_type,
            "format_version": 1,
            "base_model_name_or_path": self.base_model_name_or_path,
            "qwen_revision": self.qwen_revision,
            "qwen_attention_mode": self.attention_mode,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "decoder_state": self._decoder_state(),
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
            "trainable_components": list(self.trainable_components),
            "initialization_ancestry": dict(self.initialization_ancestry),
            "objective": self.objective.checkpoint_name,
            "upsample_factor": int(self.upsample_factor),
            "slot_token_id": self.slot_token_id,
        }

    def checkpoint_state_dict(self) -> dict[str, Tensor]:
        """Save the heads and the adapters, or all Qwen weights after a dense merge."""
        state = self.state_dict()
        selected = {}
        for name, value in state.items():
            include = name.startswith("copy_gate.") or name.startswith("frame_expand.")
            if self.lora_merged:
                include |= name.startswith("model.") or name.startswith("lm_head.")
            else:
                include |= name.endswith(".lora_A") or name.endswith(".lora_B")
            if include:
                selected[name] = value
        return selected



class NonConditionedQwen3RegenLM(Qwen3RegenLM):
    """The same ReGen heads and objective with no profile at all: an ablation.

    The decoder reads the document alone. Without the target profile the
    replacement head can only learn the marginal of the values, so the run
    measures what detection and replacement owe to the conditioning.
    """

    checkpoint_type = "non_conditioned_regen"



class TextProfileConditionedQwen3RegenLM(Qwen3RegenLM):
    """ReGen conditioned on the target profile as text inside the sequence.

    Every row is ``[profile tokens, EOS, document tokens, EOS]``: the profile
    is rendered as the 10M pool renders it, tokenized by the decoder's own
    tokenizer, and closed by the row's first EOS. The bidirectional decoder
    reads the whole row, so the document states see the profile as ordinary
    context; the copy gate, its losses, the counts and ``generate`` read only
    the positions after that EOS. Labels are ``-100`` over the profile, and
    ``edit_spans`` stay in document coordinates: ``replacement_loss`` resolves
    them against the document mask.
    """

    checkpoint_type = "text_profile_conditioned_regen"
    # The evaluation datasets prepend the drawn profile in decoder tokens.
    profile_prefix = True
    profile_separator_id: int | None = None
    # Target profiles in the prefix, one per line, profile k for the document's
    # k-th person. The model reads the prefix the same way whatever the count;
    # it is recorded so the caches and the evaluation prefixes match training.
    prefix_profiles: int = 1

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
        attention_mode: str = "bidirectional",
        replacement_objective: str = "ctc",
        prefix_profiles: int = 1,
    ) -> None:
        """Attach the decoder LoRAs and the frame expansion; record the separator."""
        super().attach_regen_heads(
            decoder_lora_config=decoder_lora_config,
            trainable_config=trainable_config,
            base_model_name_or_path=base_model_name_or_path,
            qwen_revision=qwen_revision,
            tokenizer_fingerprint=tokenizer_fingerprint,
            upsample_factor=upsample_factor,
            slot_token_id=slot_token_id,
            attention_mode=attention_mode,
            replacement_objective=replacement_objective,
        )
        separator = int(profile_separator_id)
        if not 0 <= separator < self.get_output_embeddings().out_features:
            raise ValueError("The profile separator must be an existing token")
        if separator == self.slot_token_id:
            raise ValueError(
                "The profile separator must differ from PAD, which also pads the rows"
            )
        self.profile_separator_id = separator
        if isinstance(prefix_profiles, bool) or int(prefix_profiles) < 1:
            raise ValueError("prefix_profiles must be a positive integer")
        self.prefix_profiles = int(prefix_profiles)

    def prepare_checkpoint_load(self, metadata: Mapping) -> None:
        """Refuse a checkpoint trained on another number of prefix profiles."""
        super().prepare_checkpoint_load(metadata)
        trained = int(metadata.get("prefix_profiles", 1))
        if trained != self.prefix_profiles:
            raise ValueError(
                f"The checkpoint was trained on {trained} prefix profile(s); this model "
                f"reads {self.prefix_profiles} (model.architecture.prefix_profiles)"
            )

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

    def scored_mask(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Score the document alone: the profile columns are context, never targets."""
        return self.document_mask(input_ids, attention_mask)

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return identity metadata: the shared set plus the row layout."""
        metadata = {
            **super().checkpoint_metadata(),
            "profile_separator_id": self.profile_separator_id,
            "input_layout": "text-profile-prefix-v1",
        }
        # Recorded only when it differs from one, so every checkpoint written
        # before the count existed keeps its identity.
        if self.prefix_profiles != 1:
            metadata["prefix_profiles"] = self.prefix_profiles
        return metadata
