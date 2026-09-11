"""ReGen: profile-conditioned PII regeneration as a standalone Hugging Face model.

Inference only. Load with

    from transformers import AutoModel
    model = AutoModel.from_pretrained("SprintML/ReGen", trust_remote_code=True)

Pipeline
--------
A target profile (a ``key:value; key:value`` string) is encoded by a fine-tuned
ModernBERT into four pooled slots, mapped to the VAE posterior mean, and
projected into the Qwen3 embedding space as a four-token soft prefix.  A
bidirectional Qwen3-0.6B with rank-64 LoRA on the attention projections reads
``[prefix | document]`` once.  A copy gate marks each token as *copied* or
*edited*; each maximal run of edited tokens is a span, and its replacement is
the greedy CTC decode (collapse repeats, drop PAD blanks) of the argmax over
the span's CTC frames.  Copied source tokens are preserved exactly.

A replacement may be longer than the span it replaces, and ``upsample_factor``
CTC frames per source token buy that room.  Where those frames come from is the
checkpoint's ``replacement_objective``:

``single-pass-expanded-ctc-v1``
    The decoder reads one position per token and ``frame_expand`` turns each
    token state in the span into ``upsample_factor`` frames.

``single-pass-upsampled-ctc-v1``
    The frames are sequence positions: the document is upsampled before the
    decoder reads it, every token followed by ``upsample_factor - 1`` visible
    PAD slots, and the gate reads the token's own position.  Checkpoints
    trained before ``frame_expand`` existed carry this objective and have no
    ``frame_expand`` weights.

Instead of a profile string the model can *sample* a profile latent from a
DDIM prior trained on the same posterior space.  That prior is conditioned on
a layout vector (per-field value-token counts plus the total profile length),
which is drawn from a factorized categorical fitted on the training pool.

This file depends only on ``torch`` and ``transformers``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import (
    AutoTokenizer,
    ModernBertConfig,
    ModernBertModel,
    PreTrainedConfig,
    PreTrainedModel,
    Qwen3Config,
    Qwen3Model,
)
from transformers.utils import ModelOutput, logging

logger = logging.get_logger(__name__)

# The 21 profile fields of the training pool, in layout-vector order.  Field
# ``i`` of a layout vector counts the Qwen3 tokens of that field's value.
PROFILE_FIELDS = (
    "region",
    "sex",
    "given_name",
    "last_name",
    "email",
    "date_of_birth",
    "age",
    "city",
    "state",
    "postcode",
    "country",
    "address",
    "national_id",
    "tax_id",
    "passport",
    "driver_license",
    "credit_card_number",
    "card_expiry",
    "cvv",
    "phone_number",
    "ip_address",
)
PROFILE_PAIR_SEPARATOR = ":"
PROFILE_FIELD_SEPARATOR = "; "

ENCODER_POOLINGS = {"windowed_mean": 4, "mean": 1}

# Where a span's CTC frames come from: the frame_expand head, or extra sequence
# positions (the objective trained before that head existed).
EXPANDED_CTC_OBJECTIVE = "single-pass-expanded-ctc-v1"
UPSAMPLED_CTC_OBJECTIVE = "single-pass-upsampled-ctc-v1"
REPLACEMENT_OBJECTIVES = (EXPANDED_CTC_OBJECTIVE, UPSAMPLED_CTC_OBJECTIVE)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


class ReGenConfig(PreTrainedConfig):
    """Configuration of :class:`ReGenModel`.

    ``llm_config`` is the Qwen3 backbone (run bidirectionally), ``encoder_config``
    the ModernBERT profile encoder.  Everything else describes the small heads
    trained on top of them and the DDIM profile prior.
    """

    model_type = "regen"
    sub_configs = {"llm_config": Qwen3Config, "encoder_config": ModernBertConfig}

    llm_config: dict | PreTrainedConfig | None = None
    encoder_config: dict | PreTrainedConfig | None = None

    # Profile encoder -> latent
    encoder_pooling: str = "windowed_mean"
    latent_slots: int = 4
    latent_dim: int = 768
    posterior_intermediate_dim: int = 1024
    posterior_min_log_variance: float = -30.0
    posterior_max_log_variance: float = 20.0

    # Latent -> Qwen3 soft prefix
    projector_intermediate_dim: int = 1024
    projector_rms_norm_eps: float = 1e-6

    # Decoder adapters and heads
    lora_rank: int = 64
    lora_alpha: float = 64.0
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    replacement_objective: str = EXPANDED_CTC_OBJECTIVE
    # CTC frames per source token: frame_expand's outputs under the expanded
    # objective, extra sequence positions under the upsampled one.
    upsample_factor: int = 2
    slot_token_id: int = 151643
    pad_token_id: int = 151643
    eos_token_id: int = 151645
    copy_thr: float = 0.5

    # DDIM profile prior
    ddim_model_width: int = 1024
    ddim_depth: int = 8
    ddim_timestep_embedding_dim: int = 256
    ddim_layout_fields: int = 21
    ddim_diffusion_steps: int = 1000
    ddim_sampling_steps: int = 50
    layout_max_count: int = 64
    layout_max_overhead: int = 128
    profile_fields: tuple[str, ...] = PROFILE_FIELDS

    # Provenance of the exported weights (paths, sha256, hub revisions).
    source_checkpoints: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self, **kwargs):
        if isinstance(self.llm_config, dict):
            self.llm_config = Qwen3Config(**self.llm_config)
        elif self.llm_config is None:
            self.llm_config = Qwen3Config()
        if isinstance(self.encoder_config, dict):
            self.encoder_config = ModernBertConfig(**self.encoder_config)
        elif self.encoder_config is None:
            self.encoder_config = ModernBertConfig()
        # The decoder attends bidirectionally; sdpa also reads this flag on
        # every attention module, which ReGenModel.__init__ enforces.
        self.llm_config.is_causal = False
        self.lora_targets = tuple(self.lora_targets)
        self.profile_fields = tuple(self.profile_fields)
        if self.encoder_pooling not in ENCODER_POOLINGS:
            raise ValueError(f"encoder_pooling must be one of {sorted(ENCODER_POOLINGS)}")
        if self.latent_slots != ENCODER_POOLINGS[self.encoder_pooling]:
            raise ValueError(
                f"encoder_pooling={self.encoder_pooling!r} yields "
                f"{ENCODER_POOLINGS[self.encoder_pooling]} slots, not {self.latent_slots}"
            )
        if self.replacement_objective not in REPLACEMENT_OBJECTIVES:
            raise ValueError(f"replacement_objective must be one of {list(REPLACEMENT_OBJECTIVES)}")
        if isinstance(self.upsample_factor, bool) or int(self.upsample_factor) < 1:
            raise ValueError("upsample_factor must be a positive integer")
        if not 0.0 <= self.copy_thr <= 1.0:
            raise ValueError("copy_thr must lie in [0, 1]")
        if self.ddim_layout_fields != len(self.profile_fields):
            raise ValueError("ddim_layout_fields must equal the number of profile_fields")
        if self.ddim_sampling_steps <= 0 or self.ddim_sampling_steps > self.ddim_diffusion_steps:
            raise ValueError("ddim_sampling_steps must lie in [1, ddim_diffusion_steps]")
        super().__post_init__(**kwargs)


# --------------------------------------------------------------------------
# Profile encoder, posterior, projector
# --------------------------------------------------------------------------


class ProfileEncoder(nn.Module):
    """ModernBERT with global or four-window mean pooling, in FP32."""

    def __init__(self, config: ModernBertConfig, pooling: str) -> None:
        super().__init__()
        self.model = ModernBertModel(config)
        self.pooling = pooling
        self.output_slots = ENCODER_POOLINGS[pooling]

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        if attention_mask is None:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            valid_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        if not valid_mask.any(dim=1).all():
            raise ValueError("each profile must contain at least one valid token")
        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            hidden = self.model(
                input_ids=input_ids, attention_mask=valid_mask
            ).last_hidden_state.float()
            if self.pooling == "windowed_mean":
                lengths = valid_mask.sum(dim=1, keepdim=True)
                widths = (lengths + 1) // 2
                # Rank valid tokens so padding never changes the windows.
                ranks = valid_mask.long().cumsum(dim=1) - 1
                middle_starts = (lengths - widths) // 2
                windows = torch.stack(
                    (
                        valid_mask,
                        valid_mask & (ranks < widths),
                        valid_mask & (ranks >= lengths - widths),
                        valid_mask
                        & (ranks >= middle_starts)
                        & (ranks < middle_starts + widths),
                    ),
                    dim=1,
                ).to(dtype=hidden.dtype)
                return torch.bmm(windows, hidden) / windows.sum(dim=2, keepdim=True)
            pool_mask = valid_mask.unsqueeze(-1).to(dtype=hidden.dtype)
            pooled = (hidden * pool_mask).sum(dim=1) / pool_mask.sum(dim=1)
            return pooled.unsqueeze(1)


class GaussianPosterior(nn.Module):
    """Diagonal Gaussian over the pooled slots; the mean is a residual delta."""

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        min_log_variance: float,
        max_log_variance: float,
    ) -> None:
        super().__init__()
        self.min_log_variance = float(min_log_variance)
        self.max_log_variance = float(max_log_variance)
        self.mean_projector = self._projector(dim, intermediate_dim)
        self.log_variance_projector = self._projector(dim, intermediate_dim)

    @staticmethod
    def _projector(dim: int, intermediate_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(dim, intermediate_dim, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(intermediate_dim, dim, dtype=torch.float32),
        )

    def forward(
        self,
        encoded: Tensor,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        with torch.autocast(device_type=encoded.device.type, enabled=False):
            encoded = encoded.float()
            mean = encoded + self.mean_projector(encoded)
            if not sample:
                return mean
            log_variance = self.log_variance_projector(encoded).clamp(
                self.min_log_variance, self.max_log_variance
            )
            noise = _randn(mean.shape, generator, mean.device)
            return mean + torch.exp(0.5 * log_variance) * noise


class ProfileProjector(nn.Module):
    """Map latent slots into the decoder embedding space: alpha * RMSNorm(MLP(z))."""

    def __init__(self, input_dim: int, intermediate_dim: int, output_dim: int, eps: float) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, intermediate_dim, dtype=torch.float32)
        self.activation = nn.SiLU()
        self.output_projection = nn.Linear(intermediate_dim, output_dim, dtype=torch.float32)
        self.output_norm = nn.RMSNorm(output_dim, eps=eps, elementwise_affine=True, dtype=torch.float32)
        self.alpha = nn.Parameter(torch.ones((), dtype=torch.float32))

    def forward(self, latents: Tensor) -> Tensor:
        with torch.autocast(device_type=latents.device.type, enabled=False):
            projected = self.input_projection(latents.float())
            projected = self.activation(projected)
            projected = self.output_projection(projected)
            projected = self.output_norm(projected)
            return self.alpha * projected


# --------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------


class LoRALinear(nn.Linear):
    """A frozen linear layer plus an unmerged low-rank update.

    The base weight keeps its ``nn.Linear`` name, so stock Qwen3 checkpoints
    load unchanged; ``lora_A``/``lora_B`` hold the adapter.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool,
        rank: int,
        alpha: float,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(self.rank, in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: Tensor) -> Tensor:
        base_output = F.linear(inputs, self.weight, self.bias)
        lora_a = self.lora_A.to(dtype=inputs.dtype)
        lora_b = self.lora_B.to(dtype=inputs.dtype)
        update = F.linear(F.linear(inputs, lora_a), lora_b)
        return base_output + (update * self.scaling).to(dtype=base_output.dtype)


# --------------------------------------------------------------------------
# DDIM profile prior
# --------------------------------------------------------------------------


def sinusoidal_timestep_embedding(timesteps: Tensor, dimension: int) -> Tensor:
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    return torch.cat((angles.sin(), angles.cos()), dim=1)


def cosine_alpha_bars(steps: int, offset: float = 0.008) -> Tensor:
    """Nichol-Dhariwal cosine schedule: cumulative alpha per diffusion step."""
    points = torch.linspace(0, int(steps), int(steps) + 1, dtype=torch.float64)
    alpha_bar = torch.cos(((points / int(steps)) + offset) / (1.0 + offset) * math.pi / 2.0).square()
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(min=1.0e-8, max=0.999).float()
    return torch.cumprod(1.0 - betas, dim=0)


class FiLMResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, dtype=torch.float32)
        self.film = nn.Linear(width, 2 * width, dtype=torch.float32)
        self.input_projection = nn.Linear(width, width, dtype=torch.float32)
        self.output_projection = nn.Linear(width, width, dtype=torch.float32)

    def forward(self, hidden: Tensor, context: Tensor) -> Tensor:
        scale, shift = self.film(context).chunk(2, dim=-1)
        values = self.norm(hidden) * (1.0 + scale) + shift
        values = F.silu(self.input_projection(values))
        return hidden + self.output_projection(values)


class LayoutPrior(nn.Module):
    """Factorized categorical over layout vectors.

    ``count_probs[f]`` is the distribution of field ``f``'s value-token count
    (index 0 = field absent).  ``overhead_probs[k]`` is the distribution of the
    non-value tokens (keys, separators, EOS) of a profile with ``k`` present
    fields; the total length is the sum of the counts plus that overhead.
    """

    def __init__(self, fields: int, max_count: int, max_overhead: int) -> None:
        super().__init__()
        self.register_buffer(
            "count_probs", torch.full((fields, max_count + 1), 1.0 / (max_count + 1), dtype=torch.float32)
        )
        self.register_buffer(
            "overhead_probs",
            torch.full((fields + 1, max_overhead + 1), 1.0 / (max_overhead + 1), dtype=torch.float32),
        )

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
        if n <= 0:
            raise ValueError("n must be positive")
        device = generator.device if generator is not None else torch.device("cpu")
        count_probs = self.count_probs.to(device=device, dtype=torch.float32)
        overhead_probs = self.overhead_probs.to(device=device, dtype=torch.float32)
        counts = torch.multinomial(count_probs, n, replacement=True, generator=generator).T
        present = (counts > 0).sum(dim=1)
        overhead = torch.multinomial(
            overhead_probs[present], 1, replacement=True, generator=generator
        ).squeeze(1)
        totals = (counts.sum(dim=1) + overhead).clamp_min(1)
        target = self.count_probs.device
        return counts.to(device=target), totals.to(device=target)


class ProfileDDIM(nn.Module):
    """Layout-conditional velocity-prediction DDIM over posterior-mean latents."""

    def __init__(self, config: ReGenConfig) -> None:
        super().__init__()
        width, slots = config.ddim_model_width, config.latent_slots
        self.latent_slots = slots
        self.latent_dim = config.latent_dim
        self.layout_fields = config.ddim_layout_fields
        self.diffusion_steps = config.ddim_diffusion_steps
        self.sampling_steps = config.ddim_sampling_steps
        self.timestep_embedding_dim = config.ddim_timestep_embedding_dim
        self.latent_projection = nn.Linear(config.latent_dim, width, dtype=torch.float32)
        self.time_projection = nn.Sequential(
            nn.Linear(config.ddim_timestep_embedding_dim, width, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(width, width, dtype=torch.float32),
        )
        self.layout_projection = nn.Sequential(
            nn.Linear(config.ddim_layout_fields + 1, width, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(width, width, dtype=torch.float32),
        )
        self.blocks = nn.ModuleList(FiLMResidualBlock(width) for _ in range(config.ddim_depth))
        if slots > 1:
            self.slot_embeddings = nn.Parameter(torch.empty(slots, width, dtype=torch.float32))
            nn.init.normal_(self.slot_embeddings, mean=0.0, std=0.02)
            self.slot_norms = nn.ModuleList(
                nn.LayerNorm(width, dtype=torch.float32) for _ in range(config.ddim_depth)
            )
            self.slot_mixers = nn.ModuleList(
                nn.MultiheadAttention(width, 1, dropout=0.0, batch_first=True, dtype=torch.float32)
                for _ in range(config.ddim_depth)
            )
        else:
            self.register_parameter("slot_embeddings", None)
            self.slot_norms = nn.ModuleList()
            self.slot_mixers = nn.ModuleList()
        self.output_norm = nn.LayerNorm(width, dtype=torch.float32)
        self.output_projection = nn.Linear(width, config.latent_dim, dtype=torch.float32)
        self.layout_prior = LayoutPrior(
            config.ddim_layout_fields, config.layout_max_count, config.layout_max_overhead
        )
        # Persistent so that it survives meta-device initialization in from_pretrained.
        self.register_buffer("alpha_bars", cosine_alpha_bars(config.ddim_diffusion_steps))

    def velocity(
        self, noisy_latent: Tensor, timesteps: Tensor, layout_counts: Tensor, total_lengths: Tensor
    ) -> Tensor:
        with torch.autocast(device_type=noisy_latent.device.type, enabled=False):
            time = sinusoidal_timestep_embedding(timesteps, self.timestep_embedding_dim)
            layout = torch.log1p(
                torch.cat((layout_counts.float(), total_lengths.float().unsqueeze(1)), dim=1)
            )
            context = (self.time_projection(time) + self.layout_projection(layout)).unsqueeze(1)
            hidden = self.latent_projection(noisy_latent.float())
            if self.slot_embeddings is not None:
                hidden = hidden + self.slot_embeddings.unsqueeze(0)
            for index, block in enumerate(self.blocks):
                hidden = block(hidden, context)
                if self.slot_embeddings is not None:
                    normalized = self.slot_norms[index](hidden)
                    mixed, _ = self.slot_mixers[index](
                        normalized, normalized, normalized, need_weights=False
                    )
                    hidden = hidden + mixed
            return self.output_projection(self.output_norm(hidden))

    @torch.no_grad()
    def sample(
        self,
        layout_counts: Tensor,
        total_lengths: Tensor,
        *,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        initial_noise: Tensor | None = None,
    ) -> Tensor:
        """Deterministic (eta = 0) DDIM sampling of ``[batch, slots, latent_dim]`` latents."""
        device = self.alpha_bars.device
        batch_size = layout_counts.shape[0]
        if layout_counts.ndim != 2 or layout_counts.shape[1] != self.layout_fields:
            raise ValueError(f"layout_counts must be shaped [batch, {self.layout_fields}]")
        if total_lengths.shape != (batch_size,):
            raise ValueError("total_lengths must contain one value per row")
        if (layout_counts < 0).any() or (total_lengths <= 0).any():
            raise ValueError("layout counts must be non-negative and total lengths positive")
        steps = int(steps or self.sampling_steps)
        if steps <= 0 or steps > self.diffusion_steps:
            raise ValueError("steps must lie in [1, diffusion_steps]")
        shape = (batch_size, self.latent_slots, self.latent_dim)
        if initial_noise is None:
            latent = _randn(shape, generator, device)
        else:
            if tuple(initial_noise.shape) != shape:
                raise ValueError(f"initial_noise must be shaped {shape}")
            latent = initial_noise.to(device=device, dtype=torch.float32).clone()
        layout_counts = layout_counts.to(device)
        total_lengths = total_lengths.to(device)
        schedule = torch.linspace(
            self.diffusion_steps - 1, 0, steps, device=device, dtype=torch.float64
        ).round().long()
        for index, timestep in enumerate(schedule):
            alpha = self.alpha_bars[timestep].float()
            velocity = self.velocity(latent, timestep.expand(batch_size), layout_counts, total_lengths)
            predicted_x0 = alpha.sqrt() * latent - (1.0 - alpha).sqrt() * velocity
            predicted_noise = (1.0 - alpha).sqrt() * latent + alpha.sqrt() * velocity
            previous_alpha = (
                torch.ones((), device=device, dtype=torch.float32)
                if index + 1 == len(schedule)
                else self.alpha_bars[schedule[index + 1]].float()
            )
            latent = previous_alpha.sqrt() * predicted_x0 + (1.0 - previous_alpha).sqrt() * predicted_noise
        return latent.float()


# --------------------------------------------------------------------------
# Span decoding helpers
# --------------------------------------------------------------------------


def contiguous_spans(mask: Sequence[bool]) -> list[tuple[int, int]]:
    """Half-open ``(start, end)`` runs of ``True`` values."""
    spans, start = [], None
    for index, flag in enumerate([*mask, False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            spans.append((start, index))
            start = None
    return spans


def upsample(input_ids: Tensor, attention_mask: Tensor, factor: int, slot_token_id: int) -> tuple[Tensor, Tensor]:
    """Follow every token with ``factor - 1`` visible slot tokens; token ``i`` lands at ``i * factor``."""
    ids = input_ids.repeat_interleave(factor, dim=1)
    mask = attention_mask.repeat_interleave(factor, dim=1)
    if factor > 1:
        ids[:, torch.arange(ids.shape[1], device=ids.device) % factor != 0] = slot_token_id
    return ids, mask


def collapse_ctc(ids: Sequence[int], blank_token_id: int) -> list[int]:
    """Collapse repeated tokens, then drop blanks: the standard greedy CTC decoder."""
    result, previous = [], None
    for value in ids:
        value = int(value)
        if value != previous and value != blank_token_id:
            result.append(value)
        previous = value
    return result


def _randn(shape: tuple[int, ...], generator: torch.Generator | None, device: torch.device) -> Tensor:
    """Standard normal noise, drawn on the generator's device and moved to ``device``."""
    draw_device = generator.device if generator is not None else device
    return torch.randn(shape, generator=generator, device=draw_device, dtype=torch.float32).to(device)


def _pad_rows(rows: Sequence[Sequence[int]], pad_value: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Right-pad integer rows into ``[rows, width]`` ids and a 0/1 mask."""
    width = max((len(row) for row in rows), default=0)
    ids = torch.full((len(rows), width), int(pad_value), dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for index, row in enumerate(rows):
        if row:
            ids[index, : len(row)] = torch.as_tensor(list(row), dtype=torch.long, device=device)
            mask[index, : len(row)] = 1
    return ids, mask


def _pad_stack(rows: Sequence[Tensor], pad_value) -> Tensor:
    """Right-pad 1-D tensors of one dtype into a ``[rows, width]`` tensor."""
    width = max((row.numel() for row in rows), default=0)
    out = torch.full((len(rows), width), pad_value, dtype=rows[0].dtype, device=rows[0].device)
    for index, row in enumerate(rows):
        out[index, : row.numel()] = row
    return out


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass
class ReGenOutput(ModelOutput):
    """Batched regeneration result.  All tensors are right-padded.

    ``input_ids``/``attention_mask``: the documents as tokenized (EOS included).
    ``output_ids``/``output_attention_mask``: the regenerated documents.
    ``copy_mask``: True where the source token was copied; False at edited and
    padded positions.  ``copy_probabilities``: the gate's P(copy) per source
    token.  ``edits[i]``: the edits of document ``i`` in order, each a
    ``(original_span_ids, replacement_ids)`` pair (an empty replacement is a
    deletion).  ``profile_latents``: the conditioning latents.  ``texts``: the
    decoded outputs when the model tokenized the inputs itself.
    """

    input_ids: Tensor | None = None
    attention_mask: Tensor | None = None
    output_ids: Tensor | None = None
    output_attention_mask: Tensor | None = None
    copy_mask: Tensor | None = None
    copy_probabilities: Tensor | None = None
    edits: list[list[tuple[Tensor, Tensor]]] | None = None
    profile_latents: Tensor | None = None
    texts: list[str] | None = None


class ReGenModel(PreTrainedModel):
    """Profile-conditioned document regeneration (inference only)."""

    config_class = ReGenConfig
    base_model_prefix = "regen"
    main_input_name = "input_ids"
    supports_gradient_checkpointing = False
    _supports_sdpa = True
    _supports_flash_attn = False
    _no_split_modules = ["Qwen3DecoderLayer", "ModernBertEncoderLayer", "FiLMResidualBlock"]
    # The profile stack and the DDIM run in FP32 even when the decoder is bf16.
    _keep_in_fp32_modules_strict = ["encoder", "posterior", "projector", "ddim"]

    def __init__(self, config: ReGenConfig) -> None:
        super().__init__(config)
        self.encoder = ProfileEncoder(config.encoder_config, config.encoder_pooling)
        self.posterior = GaussianPosterior(
            config.latent_dim,
            config.posterior_intermediate_dim,
            config.posterior_min_log_variance,
            config.posterior_max_log_variance,
        )
        self.projector = ProfileProjector(
            config.latent_dim,
            config.projector_intermediate_dim,
            config.llm_config.hidden_size,
            config.projector_rms_norm_eps,
        )
        self.ddim = ProfileDDIM(config)
        config.llm_config.is_causal = False
        self.model = Qwen3Model(config.llm_config)
        for layer in self.model.layers:
            for target in config.lora_targets:
                base = getattr(layer.self_attn, target)
                setattr(
                    layer.self_attn,
                    target,
                    LoRALinear(
                        base.in_features,
                        base.out_features,
                        bias=base.bias is not None,
                        rank=config.lora_rank,
                        alpha=config.lora_alpha,
                        device=base.weight.device,
                        dtype=base.weight.dtype,
                    ),
                )
        for module in self.model.modules():
            if hasattr(module, "is_causal"):
                module.is_causal = False
        self.copy_gate = nn.Linear(config.llm_config.hidden_size, 1)
        # One token state -> upsample_factor CTC frames. Trained weights carry
        # the expansion; the identity init only matters before they are loaded.
        # An upsampled-objective checkpoint has no such head, and registering
        # None keeps it out of the state dict instead of loading it randomly.
        if config.replacement_objective == EXPANDED_CTC_OBJECTIVE:
            self.frame_expand = nn.Linear(
                config.llm_config.hidden_size,
                config.upsample_factor * config.llm_config.hidden_size,
                bias=False,
            )
        else:
            self.register_module("frame_expand", None)
        self.tokenizer = None
        self.profile_tokenizer = None
        self.post_init()

    # -- weights -----------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, LoRALinear):
            nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))
            nn.init.zeros_(module.lora_B)
        elif isinstance(module, ProfileProjector):
            nn.init.ones_(module.alpha)
        elif isinstance(module, ProfileDDIM) and module.slot_embeddings is not None:
            nn.init.normal_(module.slot_embeddings, mean=0.0, std=0.02)
        elif module is getattr(self, "frame_expand", None):
            width = self.config.llm_config.hidden_size
            with torch.no_grad():
                module.weight.copy_(torch.eye(width).repeat(self.config.upsample_factor, 1))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        hub_kwargs = {
            key: kwargs[key]
            for key in ("revision", "token", "cache_dir", "local_files_only", "force_download", "proxies")
            if key in kwargs
        }
        # The tokenizers are stock Qwen3 / ModernBERT files, so no remote code
        # is ever needed for them; a weights-only directory just disables
        # regenerate() while forward() keeps working on pre-tokenized inputs.
        try:
            model.tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path, config=model.config, padding_side="left", **hub_kwargs
            )
            model.profile_tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path,
                config=model.config,
                subfolder="profile_tokenizer",
                padding_side="right",
                **hub_kwargs,
            )
        except (OSError, ValueError, KeyError) as error:
            model.tokenizer = model.profile_tokenizer = None
            logger.warning(
                "No tokenizers found next to the ReGen weights (%s); regenerate() is unavailable, "
                "forward() still accepts pre-tokenized inputs.",
                error,
            )
        return model

    # -- profiles ----------------------------------------------------------

    def format_profile(self, profile: Mapping[str, Any]) -> str:
        """Serialize a field->value mapping the way the model was trained on."""
        parts = []
        for key in self.config.profile_fields:
            value = profile.get(key)
            if value is None or value == "":
                continue
            value = str(value)
            if PROFILE_FIELD_SEPARATOR in value:
                raise ValueError(f"profile field {key!r} contains the separator {PROFILE_FIELD_SEPARATOR!r}")
            parts.append(f"{key}{PROFILE_PAIR_SEPARATOR}{value}")
        unknown = set(profile) - set(self.config.profile_fields)
        if unknown:
            raise ValueError(f"unknown profile fields: {sorted(unknown)}")
        if not parts:
            raise ValueError("profile has no non-empty field")
        return PROFILE_FIELD_SEPARATOR.join(parts)

    @torch.no_grad()
    def encode_profiles(
        self,
        profile_input_ids: Tensor,
        profile_attention_mask: Tensor | None = None,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Profile tokens -> ``[batch, latent_slots, latent_dim]`` posterior latents (mean by default)."""
        encoded = self.encoder(profile_input_ids, profile_attention_mask)
        return self.posterior(encoded, sample=sample, generator=generator)

    @torch.no_grad()
    def sample_profiles(
        self,
        n: int,
        *,
        layout_counts: Tensor | None = None,
        total_lengths: Tensor | None = None,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        initial_noise: Tensor | None = None,
    ) -> Tensor:
        """Draw ``n`` profile latents from the DDIM prior.

        Layouts default to draws from the fitted layout prior; pass
        ``layout_counts`` (``[n, fields]``) and ``total_lengths`` (``[n]``) to
        condition on explicit layouts instead.
        """
        if (layout_counts is None) != (total_lengths is None):
            raise ValueError("pass both layout_counts and total_lengths, or neither")
        if layout_counts is None:
            layout_counts, total_lengths = self.ddim.layout_prior.sample(n, generator)
        elif layout_counts.shape[0] != n:
            raise ValueError("layout_counts must have one row per requested profile")
        return self.ddim.sample(
            layout_counts.long(), total_lengths.long(), steps=steps, generator=generator, initial_noise=initial_noise
        )

    # -- regeneration ------------------------------------------------------

    def _lm_logits(self, hidden: Tensor) -> Tensor:
        weight = self.model.embed_tokens.weight
        return F.linear(hidden.to(weight.dtype), weight)

    @property
    def upsamples_sequence(self) -> bool:
        """Whether this checkpoint's CTC frames are sequence positions, not expanded states."""
        return self.config.replacement_objective == UPSAMPLED_CTC_OBJECTIVE

    def expand_frames(self, states: Tensor) -> Tensor:
        """Expand ``[n, width]`` token states into ``[n * upsample_factor, width]`` CTC frames."""
        if self.frame_expand is None:
            raise RuntimeError(
                f"{UPSAMPLED_CTC_OBJECTIVE} checkpoints have no frame_expand head; "
                "their CTC frames are sequence positions"
            )
        return self.frame_expand(states).view(-1, self.config.llm_config.hidden_size)

    def decoder_inputs(self, input_ids: Tensor, attention_mask: Tensor) -> tuple[Tensor, Tensor]:
        """The sequence the decoder reads: the document, upsampled for the older objective."""
        if not self.upsamples_sequence:
            return input_ids, attention_mask
        return upsample(
            input_ids, attention_mask, int(self.config.upsample_factor), int(self.config.slot_token_id)
        )

    def token_states(self, hidden: Tensor) -> Tensor:
        """The one-per-source-token states the copy gate reads."""
        if not self.upsamples_sequence:
            return hidden
        return hidden[:, :: int(self.config.upsample_factor)]

    def span_frames(self, hidden_row: Tensor, low: int, high: int) -> Tensor:
        """The CTC frames of source tokens ``[low, high)`` of one row's decoder states."""
        if not self.upsamples_sequence:
            return self.expand_frames(hidden_row[low:high])
        factor = int(self.config.upsample_factor)
        return hidden_row[low * factor : high * factor]

    def _backbone(self, input_ids: Tensor, attention_mask: Tensor, prefix: Tensor) -> Tensor:
        """Run ``[prefix | tokens]`` through the bidirectional decoder; return token-aligned states."""
        inputs_embeds = self.model.embed_tokens(input_ids)
        batch_size, slots, _ = prefix.shape
        combined_embeds = torch.cat((prefix.to(dtype=inputs_embeds.dtype), inputs_embeds), dim=1)
        prefix_mask = torch.ones((batch_size, slots), device=attention_mask.device, dtype=attention_mask.dtype)
        combined_mask = torch.cat((prefix_mask, attention_mask), dim=1)
        positions = combined_mask.long().cumsum(dim=1) - 1
        positions.masked_fill_(~combined_mask.bool(), 0)
        limit = getattr(self.config.llm_config, "max_position_embeddings", None)
        if limit is not None and int(combined_mask.sum(dim=1).max()) > int(limit):
            raise ValueError("document plus profile prefix exceeds the decoder position limit")
        hidden = self.model(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            position_ids=positions,
            use_cache=False,
        ).last_hidden_state
        return hidden[:, slots:, :]

    @torch.no_grad()
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        profile_latents: Tensor | None = None,
        copy_thr: float | None = None,
    ) -> ReGenOutput:
        """Regenerate tokenized documents under the given profile latents.

        ``input_ids`` may be padded on either side (``attention_mask`` marks
        real tokens); outputs are right-padded.
        """
        if profile_latents is None:
            raise ValueError("profile_latents is required: use encode_profiles or sample_profiles")
        copy_thr = self.config.copy_thr if copy_thr is None else float(copy_thr)
        if not 0.0 <= copy_thr <= 1.0:
            raise ValueError("copy_thr must lie in [0, 1]")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be shaped [batch, tokens]")
        batch_size = input_ids.shape[0]
        expected = (batch_size, self.config.latent_slots, self.config.latent_dim)
        if tuple(profile_latents.shape) != expected:
            raise ValueError(f"profile_latents must be shaped {expected}")
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        attention_mask = attention_mask.to(device=device, dtype=torch.long)
        valid = attention_mask.bool()
        pad_id = int(self.config.pad_token_id)
        slot_id = int(self.config.slot_token_id)

        prefix = self.projector(profile_latents.to(device))
        hidden = self._backbone(*self.decoder_inputs(input_ids, attention_mask), prefix)
        copy_probabilities = self.copy_gate(self.token_states(hidden)).squeeze(-1).sigmoid()
        edit_mask = copy_probabilities.lt(copy_thr) & valid

        sources, outputs, edits = [], [], []
        for row in range(batch_size):
            positions = valid[row].nonzero(as_tuple=True)[0]
            source = input_ids[row][positions].tolist()
            result, cursor, row_edits = [], 0, []
            for start, end in contiguous_spans(edit_mask[row][positions].tolist()):
                low, high = int(positions[start]), int(positions[end - 1]) + 1
                frames = self.span_frames(hidden[row], low, high)
                predicted = self._lm_logits(frames).argmax(dim=-1).tolist()
                replacement = collapse_ctc(predicted, slot_id)
                result.extend(source[cursor:start])
                result.extend(replacement)
                row_edits.append(
                    (
                        torch.tensor(source[start:end], dtype=torch.long, device=device),
                        torch.tensor(replacement, dtype=torch.long, device=device),
                    )
                )
                cursor = end
            result.extend(source[cursor:])
            sources.append(source)
            outputs.append(result)
            edits.append(row_edits)

        out_input_ids, out_attention = _pad_rows(sources, pad_id, device)
        out_output_ids, out_output_attention = _pad_rows(outputs, pad_id, device)
        copy_rows = [(~edit_mask[row][valid[row]]) for row in range(batch_size)]
        prob_rows = [copy_probabilities[row][valid[row]].float() for row in range(batch_size)]
        return ReGenOutput(
            input_ids=out_input_ids,
            attention_mask=out_attention,
            output_ids=out_output_ids,
            output_attention_mask=out_output_attention,
            copy_mask=_pad_stack(copy_rows, False),
            copy_probabilities=_pad_stack(prob_rows, 0.0),
            edits=edits,
            profile_latents=profile_latents,
        )

    @torch.no_grad()
    def regenerate(
        self,
        documents: str | Sequence[str],
        profiles: str | Sequence[str] | None = None,
        *,
        sample_profiles: bool = False,
        copy_thr: float | None = None,
        batch_size: int | None = None,
        sample_posterior: bool = False,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        layout_counts: Tensor | None = None,
        total_lengths: Tensor | None = None,
    ) -> ReGenOutput:
        """Regenerate raw documents.

        Either pass ``profiles`` (one serialized profile per document) or set
        ``sample_profiles=True`` to draw profiles from the DDIM prior.  Both at
        once, or neither, is an error.
        """
        if self.tokenizer is None or self.profile_tokenizer is None:
            raise RuntimeError("regenerate needs the tokenizers; load the model with from_pretrained")
        if isinstance(documents, str):
            documents = [documents]
        documents = list(documents)
        if not documents:
            raise ValueError("documents must not be empty")
        if sample_profiles:
            if profiles is not None:
                raise ValueError("sample_profiles=True draws profiles from the DDIM prior; do not pass profiles")
        else:
            if profiles is None:
                raise ValueError("pass one profile per document, or set sample_profiles=True")
            if isinstance(profiles, str):
                profiles = [profiles]
            profiles = list(profiles)
            if len(profiles) != len(documents):
                raise ValueError(
                    f"expected one profile per document, got {len(profiles)} profiles for {len(documents)} documents"
                )
            if layout_counts is not None or total_lengths is not None:
                raise ValueError("layout_counts/total_lengths only apply to sample_profiles=True")
        if layout_counts is not None and layout_counts.shape[0] != len(documents):
            raise ValueError("layout_counts must have one row per document")

        device = self.device
        pad_id = int(self.config.pad_token_id)
        eos_id = int(self.config.eos_token_id)
        token_rows = [
            ids + [eos_id] for ids in self.tokenizer(documents, add_special_tokens=False)["input_ids"]
        ]
        batch_size = len(documents) if batch_size is None else max(1, int(batch_size))
        chunks: list[ReGenOutput] = []
        for start in range(0, len(documents), batch_size):
            rows = token_rows[start : start + batch_size]
            # Left-pad the documents, as in training.
            width = max(len(row) for row in rows)
            input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros_like(input_ids)
            for index, row in enumerate(rows):
                input_ids[index, width - len(row) :] = torch.tensor(row, dtype=torch.long, device=device)
                attention_mask[index, width - len(row) :] = 1
            if sample_profiles:
                sliced = (
                    (layout_counts[start : start + batch_size], total_lengths[start : start + batch_size])
                    if layout_counts is not None
                    else (None, None)
                )
                latents = self.sample_profiles(
                    len(rows), layout_counts=sliced[0], total_lengths=sliced[1], steps=steps, generator=generator
                )
            else:
                encoded = self.profile_tokenizer(
                    profiles[start : start + batch_size],
                    add_special_tokens=True,
                    padding=True,
                    return_tensors="pt",
                )
                latents = self.encode_profiles(
                    encoded["input_ids"].to(device),
                    encoded["attention_mask"].to(device),
                    sample=sample_posterior,
                    generator=generator,
                )
            chunks.append(self.forward(input_ids, attention_mask, latents, copy_thr=copy_thr))

        def merge(name: str, pad_value) -> Tensor:
            rows = [row for chunk in chunks for row in getattr(chunk, name)]
            return _pad_stack(rows, pad_value)

        output_ids = merge("output_ids", pad_id)
        output_attention = merge("output_attention_mask", 0)
        texts = self.tokenizer.batch_decode(
            [ids[mask.bool()].tolist() for ids, mask in zip(output_ids, output_attention)],
            skip_special_tokens=True,
        )
        return ReGenOutput(
            input_ids=merge("input_ids", pad_id),
            attention_mask=merge("attention_mask", 0),
            output_ids=output_ids,
            output_attention_mask=output_attention,
            copy_mask=merge("copy_mask", False),
            copy_probabilities=merge("copy_probabilities", 0.0),
            edits=[edit for chunk in chunks for edit in chunk.edits],
            profile_latents=torch.cat([chunk.profile_latents for chunk in chunks], dim=0),
            texts=texts,
        )


__all__ = [
    "EXPANDED_CTC_OBJECTIVE",
    "PROFILE_FIELDS",
    "REPLACEMENT_OBJECTIVES",
    "UPSAMPLED_CTC_OBJECTIVE",
    "ReGenConfig",
    "ReGenModel",
    "ReGenOutput",
    "collapse_ctc",
    "contiguous_spans",
    "upsample",
]
