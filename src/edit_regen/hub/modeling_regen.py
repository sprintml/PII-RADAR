"""ReGen: profile-conditioned PII regeneration as a standalone Hugging Face model.

Inference only. Load with

    from transformers import AutoModel
    model = AutoModel.from_pretrained("SprintML/ReGen", trust_remote_code=True)       # ReGenModel
    model = AutoModel.from_pretrained("SprintML/ReGen-Text", trust_remote_code=True)  # ReGenTextModel

Pipeline
--------
A bidirectional Qwen3-0.6B reads a document once.  A copy gate marks each token
as *copied* or *edited*; each maximal run of edited tokens is a span, and its
replacement is the greedy CTC decode (collapse repeats, drop PAD blanks) of the
argmax over the span's CTC frames.  Copied source tokens are preserved exactly.

A replacement may be longer than the span it replaces, so CTC needs more
frames than the span has tokens -- but a frame need not be a sequence
position.  ``frame_expand`` turns one token state into ``upsample_factor``
frames, and a span is decoded from the ``upsample_factor * span_length`` frames
its own token states expand into.  The backbone therefore never carries a
position whose only purpose is to be decoded from, and PAD is both the padding
token and the CTC blank, so the objective adds one matrix and no vocabulary
row.

Two releases share this file and differ only in how the target profile reaches
the decoder:

* **ReGen** (``ReGenModel``): a ``key:value; key:value`` profile string is
  encoded by a fine-tuned ModernBERT into four pooled slots, mapped to the VAE
  posterior mean, and projected into the Qwen3 embedding space as a four-token
  soft prefix; the decoder (rank-64 LoRA on the attention projections) reads
  ``[prefix | document]``.  Instead of a profile string the model can *sample*
  a profile latent from a DDIM prior trained on the same posterior space, whose
  layout condition (per-field value-token counts plus the total profile length)
  is drawn from a factorized categorical fitted on the training pool.
* **ReGen-Text** (``ReGenTextModel``): the profile string itself, tokenized by
  the decoder's own tokenizer and closed by EOS, is placed before the document
  in the same row, ``[profile, EOS, document, EOS]``; the dense fully fine-tuned
  decoder attends over it as ordinary context, and the gate and the CTC decode
  read only the document after the row's first EOS.  Instead of a profile
  string the model can *sample* a profile from the 10M training pool, whose
  cached Qwen renderings are exactly such prefixes; ``config.profile_pool_path``
  points at that cache on the exporting host.

This file depends only on ``torch`` and ``transformers``; sampling pool
profiles additionally imports ``pyarrow`` when first used.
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

# The training objective this file implements; exported checkpoints record it.
REPLACEMENT_OBJECTIVE = "single-pass-expanded-ctc-v1"

# CTC frames per vocabulary projection while decoding, which bounds the
# transient logit tensor on a document with very many detected spans.
DECODE_CHUNK_POSITIONS = 1024

# Pool rows examined per sampled profile before giving up on a field requirement.
PROFILE_DRAW_ATTEMPTS = 1000

HUB_KWARGS = ("revision", "token", "cache_dir", "local_files_only", "force_download", "proxies")


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


class ReGenPreTrainedConfig(PreTrainedConfig):
    """The decoder side both releases share: the bidirectional Qwen3 backbone,
    its optional LoRA, and the copy gate / CTC heads trained on top.  Never
    saved on its own; see :class:`ReGenConfig` and :class:`ReGenTextConfig`.
    """

    sub_configs = {"llm_config": Qwen3Config}

    llm_config: dict | PreTrainedConfig | None = None

    # Decoder adapters and heads.  ``lora_rank == 0`` is a dense decoder.
    lora_rank: int = 64
    lora_alpha: float = 64.0
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    replacement_objective: str = REPLACEMENT_OBJECTIVE
    # CTC frames a source token expands into, which bounds how much longer a
    # replacement may be than the span it replaces.
    upsample_factor: int = 2
    slot_token_id: int = 151643
    pad_token_id: int = 151643
    eos_token_id: int = 151645
    copy_thr: float = 0.5
    profile_fields: tuple[str, ...] = PROFILE_FIELDS

    # Provenance of the exported weights (paths, sha256, hub revisions).
    source_checkpoints: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self, **kwargs):
        if isinstance(self.llm_config, dict):
            self.llm_config = Qwen3Config(**self.llm_config)
        elif self.llm_config is None:
            self.llm_config = Qwen3Config()
        # The decoder attends bidirectionally; sdpa also reads this flag on
        # every attention module, which the model's __init__ enforces.
        self.llm_config.is_causal = False
        self.lora_targets = tuple(self.lora_targets)
        self.profile_fields = tuple(self.profile_fields)
        if isinstance(self.lora_rank, bool) or int(self.lora_rank) < 0:
            raise ValueError("lora_rank must be a non-negative integer (0 = dense decoder)")
        if (int(self.lora_rank) == 0) != (not self.lora_targets):
            raise ValueError("adapters need a rank and targets, or neither")
        if self.replacement_objective != REPLACEMENT_OBJECTIVE:
            raise ValueError(f"replacement_objective must be {REPLACEMENT_OBJECTIVE!r}")
        if isinstance(self.upsample_factor, bool) or int(self.upsample_factor) < 1:
            raise ValueError("upsample_factor must be a positive integer")
        if not 0.0 <= self.copy_thr <= 1.0:
            raise ValueError("copy_thr must lie in [0, 1]")
        super().__post_init__(**kwargs)


class ReGenConfig(ReGenPreTrainedConfig):
    """Configuration of :class:`ReGenModel`.

    ``llm_config`` is the Qwen3 backbone (run bidirectionally), ``encoder_config``
    the ModernBERT profile encoder.  Everything else describes the small heads
    trained on top of them and the DDIM profile prior.
    """

    model_type = "regen"
    sub_configs = {"llm_config": Qwen3Config, "encoder_config": ModernBertConfig}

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

    # DDIM profile prior
    ddim_model_width: int = 1024
    ddim_depth: int = 8
    ddim_timestep_embedding_dim: int = 256
    ddim_layout_fields: int = 21
    ddim_diffusion_steps: int = 1000
    ddim_sampling_steps: int = 50
    layout_max_count: int = 64
    layout_max_overhead: int = 128

    def __post_init__(self, **kwargs):
        if isinstance(self.encoder_config, dict):
            self.encoder_config = ModernBertConfig(**self.encoder_config)
        elif self.encoder_config is None:
            self.encoder_config = ModernBertConfig()
        if self.encoder_pooling not in ENCODER_POOLINGS:
            raise ValueError(f"encoder_pooling must be one of {sorted(ENCODER_POOLINGS)}")
        if self.latent_slots != ENCODER_POOLINGS[self.encoder_pooling]:
            raise ValueError(
                f"encoder_pooling={self.encoder_pooling!r} yields "
                f"{ENCODER_POOLINGS[self.encoder_pooling]} slots, not {self.latent_slots}"
            )
        if self.ddim_layout_fields != len(tuple(self.profile_fields)):
            raise ValueError("ddim_layout_fields must equal the number of profile_fields")
        if self.ddim_sampling_steps <= 0 or self.ddim_sampling_steps > self.ddim_diffusion_steps:
            raise ValueError("ddim_sampling_steps must lie in [1, ddim_diffusion_steps]")
        super().__post_init__(**kwargs)


class ReGenTextConfig(ReGenPreTrainedConfig):
    """Configuration of :class:`ReGenTextModel`.

    The profile is part of ``input_ids``: ``[profile, profile_separator_id,
    document, eos_token_id]``.  ``profile_pool_path`` is the training pool cache
    the model samples profiles from (``<path>/<subset>/<split>.arrow``), an
    absolute path on the exporting host; without it, pass profiles explicitly.
    """

    model_type = "regen_text"

    lora_rank: int = 0
    lora_alpha: float = 0.0
    lora_targets: tuple[str, ...] = ()
    profile_separator_id: int = 151645
    profile_pool_path: str | None = None
    profile_pool_subsets: tuple[str, ...] = ("profiles", "mockaroo_profiles")
    profile_pool_splits: tuple[str, ...] = ("train", "validation")

    def __post_init__(self, **kwargs):
        self.profile_pool_subsets = tuple(self.profile_pool_subsets)
        self.profile_pool_splits = tuple(self.profile_pool_splits)
        if int(self.profile_separator_id) == int(self.slot_token_id):
            raise ValueError(
                "profile_separator_id must differ from PAD, which pads the rows and is the CTC blank"
            )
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
# Profile pool (ReGen-Text sampling)
# --------------------------------------------------------------------------


class ProfilePool:
    """Random access over the training pool's cached Qwen profile renderings.

    Each ``<root>/<subset>/<split>.arrow`` is an Arrow IPC stream whose rows
    carry ``input_ids`` (the ``key:value; key:value`` rendering in decoder
    tokens, closed by EOS -- exactly the prefix ReGen-Text was trained on) and
    ``profile_field_ids`` (which of the 21 fields each token belongs to).  The
    files are memory-mapped, so opening the 10M-row pool touches only headers.
    """

    def __init__(self, root: str, subsets: Sequence[str], splits: Sequence[str], eos_token_id: int) -> None:
        try:
            import pyarrow as pa
        except ImportError as error:  # pragma: no cover - environment dependent
            raise ImportError(
                "sample_profiles=True reads the training pool cache with pyarrow; "
                "install pyarrow or pass profiles explicitly"
            ) from error
        self.root = str(root)
        self.eos_token_id = int(eos_token_id)
        self.columns = []
        for subset in subsets:
            for split in splits:
                path = f"{self.root}/{subset}/{split}.arrow"
                try:
                    source = pa.memory_map(path, "r")
                except OSError as error:
                    raise FileNotFoundError(
                        f"profile pool file {path} is not on this host; ReGen-Text samples from the "
                        "training pool cache recorded in config.profile_pool_path, pass profiles instead"
                    ) from error
                table = pa.ipc.open_stream(source).read_all()
                self.columns.append((table.column("input_ids"), table.column("profile_field_ids")))
        self.sizes = [len(ids) for ids, _ in self.columns]
        self.total = sum(self.sizes)
        if self.total == 0:
            raise ValueError(f"profile pool {self.root} holds no rows")

    def __len__(self) -> int:
        return self.total

    def row(self, index: int) -> list[int]:
        """The EOS-closed decoder token ids of pool row ``index`` (over the concatenated files)."""
        for (ids, _), size in zip(self.columns, self.sizes):
            if index < size:
                row = [int(value) for value in ids[index].as_py()]
                if not row or row[-1] != self.eos_token_id or self.eos_token_id in row[:-1]:
                    raise ValueError(f"pool row {index} is not one EOS-closed profile")
                return row
            index -= size
        raise IndexError(index)

    def sample(
        self, n: int, *, required: set[int] = frozenset(), generator: torch.Generator | None = None
    ) -> list[list[int]]:
        """Draw ``n`` profiles uniformly over every file; each states every field id in ``required``."""
        if n <= 0:
            raise ValueError("n must be positive")
        device = generator.device if generator is not None else torch.device("cpu")
        required = set(required)
        rows: list[list[int]] = []
        for _ in range(n):
            draws = torch.randint(self.total, (PROFILE_DRAW_ATTEMPTS,), generator=generator, device=device)
            for draw in draws.tolist():
                index = draw
                for (_, fields), size in zip(self.columns, self.sizes):
                    if index < size:
                        break
                    index -= size
                if required <= set(fields[index].as_py()):
                    rows.append(self.row(draw))
                    break
            else:
                raise RuntimeError(
                    f"no pool profile stating the required fields in {PROFILE_DRAW_ATTEMPTS} draws"
                )
        return rows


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


def _pad_rows(
    rows: Sequence[Sequence[int]], pad_value: int, device: torch.device, *, left: bool = False
) -> tuple[Tensor, Tensor]:
    """Pad integer rows into ``[rows, width]`` ids and a 0/1 mask, on the right or the left."""
    width = max((len(row) for row in rows), default=0)
    ids = torch.full((len(rows), width), int(pad_value), dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for index, row in enumerate(rows):
        if row:
            columns = slice(width - len(row), width) if left else slice(0, len(row))
            ids[index, columns] = torch.as_tensor(list(row), dtype=torch.long, device=device)
            mask[index, columns] = 1
    return ids, mask


def _pad_stack(rows: Sequence[Tensor], pad_value) -> Tensor:
    """Right-pad 1-D tensors of one dtype into a ``[rows, width]`` tensor."""
    width = max((row.numel() for row in rows), default=0)
    out = torch.full((len(rows), width), pad_value, dtype=rows[0].dtype, device=rows[0].device)
    for index, row in enumerate(rows):
        out[index, : row.numel()] = row
    return out


def _load_tokenizer(path, config, kwargs: dict, *, padding_side: str, subfolder: str | None = None):
    """The stock tokenizer saved next to the weights, or None (with a warning) when absent."""
    hub_kwargs = {key: kwargs[key] for key in HUB_KWARGS if key in kwargs}
    if subfolder is not None:
        hub_kwargs["subfolder"] = subfolder
    try:
        return AutoTokenizer.from_pretrained(path, config=config, padding_side=padding_side, **hub_kwargs)
    except (OSError, ValueError, KeyError) as error:
        logger.warning(
            "No tokenizer found next to the ReGen weights at %s (%s); regenerate() is unavailable, "
            "forward() still accepts pre-tokenized inputs.",
            subfolder or path,
            error,
        )
        return None


# --------------------------------------------------------------------------
# Models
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
    deletion).  ``texts``: the decoded outputs when the model tokenized the
    inputs itself.

    ``profile_latents``: ReGen's conditioning latents.  ``profile_ids``/
    ``profile_attention_mask``/``profile_texts``: ReGen-Text's profile prefixes
    (EOS included) and their decoded text.
    """

    input_ids: Tensor | None = None
    attention_mask: Tensor | None = None
    output_ids: Tensor | None = None
    output_attention_mask: Tensor | None = None
    copy_mask: Tensor | None = None
    copy_probabilities: Tensor | None = None
    edits: list[list[tuple[Tensor, Tensor]]] | None = None
    profile_latents: Tensor | None = None
    profile_ids: Tensor | None = None
    profile_attention_mask: Tensor | None = None
    profile_texts: list[str] | None = None
    texts: list[str] | None = None


def _merge_chunks(chunks: Sequence[ReGenOutput], pad_id: int, tokenizer) -> ReGenOutput:
    """Concatenate per-chunk outputs (re-padding to the widest row) and decode the texts."""

    def merge(name: str, pad_value) -> Tensor:
        return _pad_stack([row for chunk in chunks for row in getattr(chunk, name)], pad_value)

    def decode(ids: Tensor, mask: Tensor) -> list[str]:
        return tokenizer.batch_decode(
            [row[flags.bool()].tolist() for row, flags in zip(ids, mask)], skip_special_tokens=True
        )

    fields: dict[str, Any] = {
        "input_ids": merge("input_ids", pad_id),
        "attention_mask": merge("attention_mask", 0),
        "output_ids": merge("output_ids", pad_id),
        "output_attention_mask": merge("output_attention_mask", 0),
        "copy_mask": merge("copy_mask", False),
        "copy_probabilities": merge("copy_probabilities", 0.0),
        "edits": [edit for chunk in chunks for edit in chunk.edits],
    }
    if chunks[0].profile_latents is not None:
        fields["profile_latents"] = torch.cat([chunk.profile_latents for chunk in chunks], dim=0)
    if chunks[0].profile_ids is not None:
        fields["profile_ids"] = merge("profile_ids", pad_id)
        fields["profile_attention_mask"] = merge("profile_attention_mask", 0)
        fields["profile_texts"] = decode(fields["profile_ids"], fields["profile_attention_mask"])
    fields["texts"] = decode(fields["output_ids"], fields["output_attention_mask"])
    return ReGenOutput(**fields)


class ReGenPreTrainedModel(PreTrainedModel):
    """The decoder both releases share: bidirectional Qwen3 (dense or with LoRA),
    the copy gate, ``frame_expand`` and the single-pass CTC span decode.
    """

    base_model_prefix = "regen"
    main_input_name = "input_ids"
    supports_gradient_checkpointing = False
    _supports_sdpa = True
    _supports_flash_attn = False
    _no_split_modules = ["Qwen3DecoderLayer"]

    def __init__(self, config: ReGenPreTrainedConfig) -> None:
        super().__init__(config)
        config.llm_config.is_causal = False
        self.model = Qwen3Model(config.llm_config)
        if int(config.lora_rank) > 0:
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
        self.frame_expand = nn.Linear(
            config.llm_config.hidden_size,
            config.upsample_factor * config.llm_config.hidden_size,
            bias=False,
        )
        self.tokenizer = None

    # -- weights -----------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, LoRALinear):
            nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))
            nn.init.zeros_(module.lora_B)
        elif module is getattr(self, "frame_expand", None):
            width = self.config.llm_config.hidden_size
            with torch.no_grad():
                module.weight.copy_(torch.eye(width).repeat(self.config.upsample_factor, 1))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        # The tokenizer is a stock Qwen3 file, so no remote code is ever needed
        # for it; a weights-only directory just disables regenerate() while
        # forward() keeps working on pre-tokenized inputs.
        model.tokenizer = _load_tokenizer(
            pretrained_model_name_or_path, model.config, kwargs, padding_side="left"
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

    # -- decoding ----------------------------------------------------------

    def _lm_logits(self, hidden: Tensor) -> Tensor:
        weight = self.model.embed_tokens.weight
        return F.linear(hidden.to(weight.dtype), weight)

    def expand_frames(self, states: Tensor) -> Tensor:
        """Expand ``[n, width]`` token states into ``[n * upsample_factor, width]`` CTC frames.

        Frames stay in token order: token ``i``'s frames occupy
        ``i * upsample_factor`` onward, which is what makes a span's frame
        block contiguous and its capacity proportional to its length.
        """
        return self.frame_expand(states).view(-1, self.config.llm_config.hidden_size)

    def _backbone(self, input_ids: Tensor, attention_mask: Tensor, prefix: Tensor | None = None) -> Tensor:
        """Run ``[prefix | tokens]`` through the bidirectional decoder; return token-aligned states.

        Positions count real tokens from the left of each row (``cummask - 1``),
        so left padding is invisible and a soft or text prefix shifts the document.
        """
        inputs_embeds = self.model.embed_tokens(input_ids)
        mask = attention_mask
        slots = 0
        if prefix is not None:
            batch_size, slots, _ = prefix.shape
            inputs_embeds = torch.cat((prefix.to(dtype=inputs_embeds.dtype), inputs_embeds), dim=1)
            prefix_mask = torch.ones((batch_size, slots), device=mask.device, dtype=mask.dtype)
            mask = torch.cat((prefix_mask, mask), dim=1)
        positions = mask.long().cumsum(dim=1) - 1
        positions.masked_fill_(~mask.bool(), 0)
        limit = getattr(self.config.llm_config, "max_position_embeddings", None)
        if limit is not None and int(mask.sum(dim=1).max()) > int(limit):
            raise ValueError("document plus profile prefix exceeds the decoder position limit")
        hidden = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
        ).last_hidden_state
        return hidden[:, slots:, :]

    def _tokenize_documents(self, documents: Sequence[str]) -> list[list[int]]:
        """Decoder ids of each document with EOS appended and no BOS, as in training."""
        eos_id = int(self.config.eos_token_id)
        return [ids + [eos_id] for ids in self.tokenizer(list(documents), add_special_tokens=False)["input_ids"]]

    def _decode(
        self,
        input_ids: Tensor,
        hidden: Tensor,
        copy_probabilities: Tensor,
        document: Tensor,
        copy_thr: float,
    ) -> dict[str, Any]:
        """Gate, span, CTC-decode and splice the ``document`` positions of each row.

        Returns the :class:`ReGenOutput` fields in document coordinates:
        ``document`` selects the columns that are the document (all valid
        columns for ReGen, the columns after the profile for ReGen-Text).
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device
        pad_id = int(self.config.pad_token_id)
        slot_id = int(self.config.slot_token_id)
        factor = int(self.config.upsample_factor)
        edit_mask = copy_probabilities.lt(copy_thr) & document

        # Plan every detected span on the host first, so the decode is one
        # expansion and projection over all of their states, not one per span.
        host_mask, host_ids, host_edits = document.cpu(), input_ids.cpu(), edit_mask.cpu()
        rows: list[int] = []
        columns: list[int] = []
        sources: list[list[int]] = []
        plans: list[list[tuple[int, int, int, int]]] = []
        for row in range(batch_size):
            keep = host_mask[row]
            positions = keep.nonzero(as_tuple=True)[0]
            sources.append(host_ids[row][keep].tolist())
            plan = []
            for start, end in contiguous_spans(host_edits[row][keep].tolist()):
                low, high = int(positions[start]), int(positions[end - 1]) + 1
                plan.append((start, end, len(columns) * factor, (high - low) * factor))
                rows.extend([row] * (high - low))
                columns.extend(range(low, high))
            plans.append(plan)

        predicted: list[int] = []
        if columns:
            states = hidden[
                torch.tensor(rows, dtype=torch.long, device=hidden.device),
                torch.tensor(columns, dtype=torch.long, device=hidden.device),
            ]
            # Chunk the source states so the transient logit tensor is bounded
            # in frames, which is what the projection actually produces.
            for chunk in states.split(max(1, DECODE_CHUNK_POSITIONS // factor)):
                predicted.extend(self._lm_logits(self.expand_frames(chunk)).argmax(dim=-1).tolist())

        outputs, edits = [], []
        for source, plan in zip(sources, plans):
            result, cursor, row_edits = [], 0, []
            for start, end, offset, count in plan:
                replacement = collapse_ctc(predicted[offset : offset + count], slot_id)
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
            outputs.append(result)
            edits.append(row_edits)

        out_input_ids, out_attention = _pad_rows(sources, pad_id, device)
        out_output_ids, out_output_attention = _pad_rows(outputs, pad_id, device)
        copy_rows = [(~edit_mask[row][document[row]]) for row in range(batch_size)]
        prob_rows = [copy_probabilities[row][document[row]].float() for row in range(batch_size)]
        return {
            "input_ids": out_input_ids,
            "attention_mask": out_attention,
            "output_ids": out_output_ids,
            "output_attention_mask": out_output_attention,
            "copy_mask": _pad_stack(copy_rows, False),
            "copy_probabilities": _pad_stack(prob_rows, 0.0),
            "edits": edits,
        }

    def _check_forward_inputs(self, input_ids: Tensor, attention_mask: Tensor | None, copy_thr: float | None):
        copy_thr = self.config.copy_thr if copy_thr is None else float(copy_thr)
        if not 0.0 <= copy_thr <= 1.0:
            raise ValueError("copy_thr must lie in [0, 1]")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be shaped [batch, tokens]")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        return attention_mask.to(device=input_ids.device, dtype=torch.long), copy_thr


class ReGenModel(ReGenPreTrainedModel):
    """Latent-conditioned document regeneration (inference only)."""

    config_class = ReGenConfig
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
        self.profile_tokenizer = None
        self.post_init()

    # -- weights -----------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, ProfileProjector):
            nn.init.ones_(module.alpha)
        elif isinstance(module, ProfileDDIM) and module.slot_embeddings is not None:
            nn.init.normal_(module.slot_embeddings, mean=0.0, std=0.02)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model.profile_tokenizer = _load_tokenizer(
            pretrained_model_name_or_path,
            model.config,
            kwargs,
            padding_side="right",
            subfolder="profile_tokenizer",
        )
        return model

    # -- profiles ----------------------------------------------------------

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
        attention_mask, copy_thr = self._check_forward_inputs(input_ids, attention_mask, copy_thr)
        expected = (input_ids.shape[0], self.config.latent_slots, self.config.latent_dim)
        if tuple(profile_latents.shape) != expected:
            raise ValueError(f"profile_latents must be shaped {expected}")
        valid = attention_mask.bool()
        prefix = self.projector(profile_latents.to(input_ids.device))
        hidden = self._backbone(input_ids, attention_mask, prefix)
        copy_probabilities = self.copy_gate(hidden).squeeze(-1).sigmoid()
        return ReGenOutput(
            **self._decode(input_ids, hidden, copy_probabilities, valid, copy_thr),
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
        token_rows = self._tokenize_documents(documents)
        batch_size = len(documents) if batch_size is None else max(1, int(batch_size))
        chunks: list[ReGenOutput] = []
        for start in range(0, len(documents), batch_size):
            # Left-pad the documents, as in training.
            input_ids, attention_mask = _pad_rows(token_rows[start : start + batch_size], pad_id, device, left=True)
            if sample_profiles:
                sliced = (
                    (layout_counts[start : start + batch_size], total_lengths[start : start + batch_size])
                    if layout_counts is not None
                    else (None, None)
                )
                latents = self.sample_profiles(
                    input_ids.shape[0], layout_counts=sliced[0], total_lengths=sliced[1], steps=steps, generator=generator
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
        return _merge_chunks(chunks, pad_id, self.tokenizer)


class ReGenTextModel(ReGenPreTrainedModel):
    """Text-conditioned document regeneration (inference only).

    Every row is ``[profile tokens, EOS, document tokens, EOS]``; the columns
    after the row's first EOS are the document, and every output is in the
    document's coordinates.
    """

    config_class = ReGenTextConfig

    def __init__(self, config: ReGenTextConfig) -> None:
        super().__init__(config)
        self._profile_pool: ProfilePool | None = None
        self.post_init()

    # -- rows --------------------------------------------------------------

    def document_mask(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """True at the columns after each row's first profile separator: the document, its EOS included."""
        valid = attention_mask.bool()
        separator = input_ids.eq(int(self.config.profile_separator_id)) & valid
        if not separator.any(dim=1).all():
            raise ValueError("every row of a text-conditioned batch must carry a profile closed by EOS before the document")
        # Zero up to and on the first separator, positive after it; a later EOS
        # (the document's own) counts as document.
        closed = separator.long().cumsum(dim=1) - separator.long()
        document = valid & closed.gt(0)
        if not document.any(dim=1).all():
            raise ValueError("a row has a profile but no document after its EOS")
        return document

    def tokenize_profiles(self, profiles: Sequence[str | Mapping[str, Any]]) -> list[list[int]]:
        """Decoder ids of each profile, closed by the separator: the prefix the model was trained on.

        Mappings are rendered with :meth:`format_profile`.  A profile whose text
        tokenizes to the separator itself is refused, because the model splits
        the row on its first occurrence.
        """
        if self.tokenizer is None:
            raise RuntimeError("tokenize_profiles needs the tokenizer; load the model with from_pretrained")
        texts = [self.format_profile(profile) if isinstance(profile, Mapping) else str(profile) for profile in profiles]
        separator = int(self.config.profile_separator_id)
        prefixes = []
        for index, ids in enumerate(self.tokenizer(texts, add_special_tokens=False)["input_ids"]):
            if separator in ids:
                raise ValueError(f"profile {index} contains the separator token {separator}, which closes the profile")
            prefixes.append([*ids, separator])
        return prefixes

    # -- pool --------------------------------------------------------------

    @property
    def profile_pool(self) -> ProfilePool:
        """The training pool recorded in the config, opened on first use."""
        if self._profile_pool is None:
            if self.config.profile_pool_path is None:
                raise ValueError("this export records no profile_pool_path; pass profiles instead of sampling")
            self._profile_pool = ProfilePool(
                self.config.profile_pool_path,
                self.config.profile_pool_subsets,
                self.config.profile_pool_splits,
                self.config.profile_separator_id,
            )
        return self._profile_pool

    def sample_profile_ids(
        self,
        n: int,
        *,
        required_fields: Sequence[str] | None = None,
        generator: torch.Generator | None = None,
    ) -> list[list[int]]:
        """Draw ``n`` EOS-closed profile prefixes from the pool, each stating every field in ``required_fields``."""
        fields = tuple(self.config.profile_fields)
        unknown = sorted(set(required_fields or ()) - set(fields))
        if unknown:
            raise ValueError(f"unknown profile fields: {unknown}")
        required = {fields.index(name) for name in required_fields or ()}
        return self.profile_pool.sample(n, required=required, generator=generator)

    # -- regeneration ------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        copy_thr: float | None = None,
    ) -> ReGenOutput:
        """Regenerate the documents of ``[profile, EOS, document, EOS]`` rows.

        ``input_ids`` may be padded on either side (``attention_mask`` marks
        real tokens); outputs are right-padded and cover the document only.
        """
        attention_mask, copy_thr = self._check_forward_inputs(input_ids, attention_mask, copy_thr)
        document = self.document_mask(input_ids, attention_mask)
        hidden = self._backbone(input_ids, attention_mask)
        copy_probabilities = self.copy_gate(hidden).squeeze(-1).sigmoid()
        profile = attention_mask.bool() & ~document
        profile_ids, profile_attention_mask = _pad_rows(
            [input_ids[row][profile[row]].tolist() for row in range(input_ids.shape[0])],
            int(self.config.pad_token_id),
            input_ids.device,
        )
        return ReGenOutput(
            **self._decode(input_ids, hidden, copy_probabilities, document, copy_thr),
            profile_ids=profile_ids,
            profile_attention_mask=profile_attention_mask,
        )

    @torch.no_grad()
    def regenerate(
        self,
        documents: str | Sequence[str],
        profiles: str | Mapping[str, Any] | Sequence[str | Mapping[str, Any]] | None = None,
        *,
        sample_profiles: bool = False,
        required_fields: Sequence[str] | None = None,
        copy_thr: float | None = None,
        batch_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> ReGenOutput:
        """Regenerate raw documents.

        Either pass ``profiles`` (one ``key:value; key:value`` string or field
        mapping per document) or set ``sample_profiles=True`` to draw profiles
        from the training pool, optionally requiring fields.  Both at once, or
        neither, is an error.
        """
        if self.tokenizer is None:
            raise RuntimeError("regenerate needs the tokenizer; load the model with from_pretrained")
        if isinstance(documents, str):
            documents = [documents]
        documents = list(documents)
        if not documents:
            raise ValueError("documents must not be empty")
        if sample_profiles:
            if profiles is not None:
                raise ValueError("sample_profiles=True draws profiles from the pool; do not pass profiles")
            prefixes = self.sample_profile_ids(len(documents), required_fields=required_fields, generator=generator)
        else:
            if profiles is None:
                raise ValueError("pass one profile per document, or set sample_profiles=True")
            if required_fields is not None:
                raise ValueError("required_fields only applies to sample_profiles=True")
            if isinstance(profiles, (str, Mapping)):
                profiles = [profiles]
            profiles = list(profiles)
            if len(profiles) != len(documents):
                raise ValueError(
                    f"expected one profile per document, got {len(profiles)} profiles for {len(documents)} documents"
                )
            prefixes = self.tokenize_profiles(profiles)

        device = self.device
        pad_id = int(self.config.pad_token_id)
        rows = [[*prefix, *document] for prefix, document in zip(prefixes, self._tokenize_documents(documents))]
        batch_size = len(documents) if batch_size is None else max(1, int(batch_size))
        chunks: list[ReGenOutput] = []
        for start in range(0, len(documents), batch_size):
            # Left-pad the rows, as in training.
            input_ids, attention_mask = _pad_rows(rows[start : start + batch_size], pad_id, device, left=True)
            chunks.append(self.forward(input_ids, attention_mask, copy_thr=copy_thr))
        return _merge_chunks(chunks, pad_id, self.tokenizer)


__all__ = [
    "PROFILE_FIELDS",
    "REPLACEMENT_OBJECTIVE",
    "ProfilePool",
    "ReGenConfig",
    "ReGenModel",
    "ReGenOutput",
    "ReGenTextConfig",
    "ReGenTextModel",
    "collapse_ctc",
    "contiguous_spans",
]
