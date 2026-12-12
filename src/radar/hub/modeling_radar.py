"""PII-RADAR: profile-conditioned PII regeneration as a standalone Hugging Face model.

Inference only. Load with

    from transformers import AutoModel
    model = AutoModel.from_pretrained("SprintML/PII-RADAR", trust_remote_code=True)  # RadarModel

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

The target profile reaches the decoder as text: the ``key:value; key:value``
profile string, tokenized by the decoder's own tokenizer and closed by EOS, is
placed before the document in the same row, ``[profile, EOS, document, EOS]``;
the dense fully fine-tuned decoder attends over it as ordinary context, and the
gate and the CTC decode read only the document after the row's first EOS.
Instead of a profile string the model can *sample* a profile from the 10M
training pool, whose cached Qwen renderings are exactly such prefixes;
``config.profile_pool_path`` points at that cache on the exporting host.

A model trained on several people per document reads ``config.prefix_profiles``
profiles in every prefix, one per line, still closed by one EOS: the k-th line
is what the document's k-th person is rewritten towards, persons counted in
order of first mention, and person k > n takes line (k - 1) mod n + 1.  A
document with fewer people than lines still gets every line; the unused ones
are drawn from the pool, as in training.

Ablation exports change one of three things, each recorded in the config:
``attention_mode="causal"`` lets a position attend only to what precedes it;
``replacement_objective=LEFT_TO_RIGHT_OBJECTIVE`` reads a span's frames left to
right up to the first PAD, repeats kept, instead of CTC-collapsing them; and
``profile_conditioned=False`` drops the profile, so a row is ``[document, EOS]``
and the whole row is the document.

An export holds either every weight in ``model.safetensors`` or, when
``config.checkpoints`` names several checkpoints of one run, only each
checkpoint's trained tensors (LoRA adapters and heads) under
``checkpoints/<name>.safetensors``.  The frozen decoder of the second layout is
the stock ``config.base_model`` at ``config.base_model_revision``, read when the
model loads; ``from_pretrained(..., checkpoint=<name>)`` picks one and
:meth:`RadarModel.load_checkpoint` swaps another in place:

    model = AutoModel.from_pretrained(path, trust_remote_code=True, checkpoint="checkpoint-3905")
    model.load_checkpoint("checkpoint-7029")

This file depends only on ``torch`` and ``transformers``; sampling pool
profiles additionally imports ``pyarrow`` when first used, and the checkpoint
layout reads its files with ``safetensors``, which ``transformers`` installs.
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
    PreTrainedConfig,
    PreTrainedModel,
    Qwen3Config,
    Qwen3Model,
)
from transformers.utils import ModelOutput, logging

logger = logging.get_logger(__name__)

# The 21 profile fields of the training pool, in the order a profile is rendered.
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
# What separates the profiles of a several-profile prefix.
PROFILE_PREFIX_SEPARATOR = "\n"

# The training objectives this file implements, by the name a checkpoint
# records: CTC over a span's frames (PII-RADAR's own), and the left-to-right
# cross-entropy ablation, whose frames hold the replacement and then PAD.
REPLACEMENT_OBJECTIVE = "single-pass-expanded-ctc-v1"
LEFT_TO_RIGHT_OBJECTIVE = "single-pass-expanded-left-to-right-ce-v1"
REPLACEMENT_OBJECTIVES = (REPLACEMENT_OBJECTIVE, LEFT_TO_RIGHT_OBJECTIVE)
ATTENTION_MODES = ("bidirectional", "causal")

# CTC frames per vocabulary projection while decoding, which bounds the
# transient logit tensor on a document with very many detected spans.
DECODE_CHUNK_POSITIONS = 1024

# Pool rows examined per sampled profile before giving up on a field requirement.
PROFILE_DRAW_ATTEMPTS = 1000

HUB_KWARGS = ("revision", "token", "cache_dir", "local_files_only", "force_download", "proxies")

# Where an export of several checkpoints keeps each one's trained tensors, and
# the stock decoder's weights file those tensors sit on.
CHECKPOINT_DIRECTORY = "checkpoints"
BASE_WEIGHTS_FILE = "model.safetensors"
BASE_WEIGHTS_INDEX_FILE = "model.safetensors.index.json"


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


class RadarConfig(PreTrainedConfig):
    """Configuration of :class:`RadarModel`.

    The decoder side is the Qwen3 backbone (bidirectional unless
    ``attention_mode`` says otherwise), its optional LoRA and the copy gate /
    frame heads trained on top.  The profile is part of ``input_ids``:
    ``[profile, profile_separator_id, document, eos_token_id]``, or
    ``[document, eos_token_id]`` when ``profile_conditioned`` is false.
    ``profile_pool_path`` is the training pool cache the model samples profiles
    from (``<path>/<subset>/<split>.arrow``), an absolute path on the exporting
    host; without it, pass profiles explicitly.  ``prefix_profiles`` is how many
    profiles the prefix holds, joined by ``PROFILE_PREFIX_SEPARATOR``.
    """

    model_type = "radar"
    sub_configs = {"llm_config": Qwen3Config}

    llm_config: dict | PreTrainedConfig | None = None

    # Decoder adapters and heads.  ``lora_rank == 0`` is a dense decoder.
    lora_rank: int = 0
    lora_alpha: float = 0.0
    lora_targets: tuple[str, ...] = ()
    attention_mode: str = "bidirectional"
    replacement_objective: str = REPLACEMENT_OBJECTIVE
    # CTC frames a source token expands into, which bounds how much longer a
    # replacement may be than the span it replaces.
    upsample_factor: int = 2
    slot_token_id: int = 151643
    pad_token_id: int = 151643
    eos_token_id: int = 151645
    copy_thr: float = 0.5
    profile_conditioned: bool = True
    profile_fields: tuple[str, ...] = PROFILE_FIELDS
    profile_separator_id: int = 151645
    profile_pool_path: str | None = None
    profile_pool_subsets: tuple[str, ...] = ("profiles", "mockaroo_profiles")
    profile_pool_splits: tuple[str, ...] = ("train", "validation")
    # Profiles in every prefix, one per person in order of first mention.
    prefix_profiles: int = 1

    # Provenance of the exported weights (paths, sha256, hub revisions).
    source_checkpoints: dict[str, Any] = field(default_factory=dict)

    # Several checkpoints of one run: each name is ``checkpoints/<name>.safetensors``
    # holding that checkpoint's trained tensors only, loaded over the stock
    # ``base_model`` decoder at ``base_model_revision``.  Empty: ``model.safetensors``
    # holds every weight.
    checkpoints: tuple[str, ...] = ()
    default_checkpoint: str | None = None
    base_model: str | None = None
    base_model_revision: str | None = None

    def __post_init__(self, **kwargs):
        if isinstance(self.llm_config, dict):
            self.llm_config = Qwen3Config(**self.llm_config)
        elif self.llm_config is None:
            self.llm_config = Qwen3Config()
        if self.attention_mode not in ATTENTION_MODES:
            raise ValueError(f"attention_mode must be one of {ATTENTION_MODES}")
        # The decoder builds its mask from this flag; sdpa also reads it on
        # every attention module, which the model's __init__ sets alike.
        self.llm_config.is_causal = self.attention_mode == "causal"
        self.lora_targets = tuple(self.lora_targets)
        self.profile_fields = tuple(self.profile_fields)
        self.profile_pool_subsets = tuple(self.profile_pool_subsets)
        self.profile_pool_splits = tuple(self.profile_pool_splits)
        self.checkpoints = tuple(self.checkpoints)
        if self.checkpoints:
            if not self.base_model:
                raise ValueError("an export of trained tensors only needs the base_model they sit on")
            if self.default_checkpoint is None:
                self.default_checkpoint = self.checkpoints[-1]
            if self.default_checkpoint not in self.checkpoints:
                raise ValueError(f"default_checkpoint {self.default_checkpoint!r} is not one of {self.checkpoints}")
        elif self.default_checkpoint is not None:
            raise ValueError("default_checkpoint names one of checkpoints, and there are none")
        if isinstance(self.lora_rank, bool) or int(self.lora_rank) < 0:
            raise ValueError("lora_rank must be a non-negative integer (0 = dense decoder)")
        if (int(self.lora_rank) == 0) != (not self.lora_targets):
            raise ValueError("adapters need a rank and targets, or neither")
        if self.replacement_objective not in REPLACEMENT_OBJECTIVES:
            raise ValueError(f"replacement_objective must be one of {REPLACEMENT_OBJECTIVES}")
        if isinstance(self.upsample_factor, bool) or int(self.upsample_factor) < 1:
            raise ValueError("upsample_factor must be a positive integer")
        if not 0.0 <= self.copy_thr <= 1.0:
            raise ValueError("copy_thr must lie in [0, 1]")
        if isinstance(self.prefix_profiles, bool) or int(self.prefix_profiles) < 1:
            raise ValueError("prefix_profiles must be a positive integer")
        if not self.profile_conditioned and int(self.prefix_profiles) != 1:
            raise ValueError("an unconditioned PII-RADAR model reads no profile, so prefix_profiles must be 1")
        if int(self.profile_separator_id) == int(self.slot_token_id):
            raise ValueError(
                "profile_separator_id must differ from PAD, which pads the rows and is the CTC blank"
            )
        super().__post_init__(**kwargs)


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
# Profile pool
# --------------------------------------------------------------------------


class ProfilePool:
    """Random access over the training pool's cached Qwen profile renderings.

    Each ``<root>/<subset>/<split>.arrow`` is an Arrow IPC stream whose rows
    carry ``input_ids`` (the ``key:value; key:value`` rendering in decoder
    tokens, closed by EOS -- exactly the prefix PII-RADAR was trained on) and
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
                        f"profile pool file {path} is not on this host; PII-RADAR samples from the "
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


def read_left_to_right(ids: Sequence[int], stop_token_id: int) -> list[int]:
    """Every token before the first stop, repeats kept: the left-to-right decoder."""
    result = []
    for value in ids:
        value = int(value)
        if value == stop_token_id:
            break
        result.append(value)
    return result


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
            "No tokenizer found next to the PII-RADAR weights at %s (%s); regenerate() is unavailable, "
            "forward() still accepts pre-tokenized inputs.",
            subfolder or path,
            error,
        )
        return None


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


@dataclass
class RadarOutput(ModelOutput):
    """Batched regeneration result.  All tensors are right-padded.

    ``input_ids``/``attention_mask``: the documents as tokenized (EOS included).
    ``output_ids``/``output_attention_mask``: the regenerated documents.
    ``copy_mask``: True where the source token was copied; False at edited and
    padded positions.  ``copy_probabilities``: the gate's P(copy) per source
    token.  ``edits[i]``: the edits of document ``i`` in order, each a
    ``(original_span_ids, replacement_ids)`` pair (an empty replacement is a
    deletion).  ``texts``: the decoded outputs when the model tokenized the
    inputs itself.

    ``profile_ids``/``profile_attention_mask``/``profile_texts``: the profile
    prefixes (EOS included) and their decoded text.
    """

    input_ids: Tensor | None = None
    attention_mask: Tensor | None = None
    output_ids: Tensor | None = None
    output_attention_mask: Tensor | None = None
    copy_mask: Tensor | None = None
    copy_probabilities: Tensor | None = None
    edits: list[list[tuple[Tensor, Tensor]]] | None = None
    profile_ids: Tensor | None = None
    profile_attention_mask: Tensor | None = None
    profile_texts: list[str] | None = None
    texts: list[str] | None = None


def _merge_chunks(chunks: Sequence[RadarOutput], pad_id: int, tokenizer) -> RadarOutput:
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
    fields["profile_ids"] = merge("profile_ids", pad_id)
    fields["profile_attention_mask"] = merge("profile_attention_mask", 0)
    fields["profile_texts"] = decode(fields["profile_ids"], fields["profile_attention_mask"])
    fields["texts"] = decode(fields["output_ids"], fields["output_attention_mask"])
    return RadarOutput(**fields)


class RadarModel(PreTrainedModel):
    """Text-conditioned document regeneration (inference only).

    A bidirectional Qwen3 (dense or with LoRA), the copy gate, ``frame_expand``
    and the single-pass CTC span decode.  Every row is ``[profile tokens, EOS,
    document tokens, EOS]``; the columns after the row's first EOS are the
    document, and every output is in the document's coordinates.  The config
    may swap in one ablation: causal attention, the left-to-right reading, or
    no profile at all (rows ``[document tokens, EOS]``).
    """

    config_class = RadarConfig
    base_model_prefix = "radar"
    main_input_name = "input_ids"
    supports_gradient_checkpointing = False
    _supports_sdpa = True
    _supports_flash_attn = False
    _no_split_modules = ["Qwen3DecoderLayer"]

    def __init__(self, config: RadarConfig) -> None:
        super().__init__(config)
        causal = config.attention_mode == "causal"
        config.llm_config.is_causal = causal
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
                module.is_causal = causal
        self.copy_gate = nn.Linear(config.llm_config.hidden_size, 1)
        # One token state -> upsample_factor CTC frames. Trained weights carry
        # the expansion; the identity init only matters before they are loaded.
        self.frame_expand = nn.Linear(
            config.llm_config.hidden_size,
            config.upsample_factor * config.llm_config.hidden_size,
            bias=False,
        )
        self.tokenizer = None
        self._profile_pool: ProfilePool | None = None
        # Which of config.checkpoints is loaded, and where its siblings are read from.
        self.checkpoint: str | None = None
        self._checkpoint_source: tuple[str, dict[str, Any]] | None = None
        self.post_init()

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
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, checkpoint: str | None = None, **kwargs):
        """Load an export; ``checkpoint`` picks one of ``config.checkpoints`` (default: the config's own)."""
        hub_kwargs = {key: kwargs[key] for key in HUB_KWARGS if key in kwargs}
        config = kwargs.get("config")
        if not isinstance(config, RadarConfig):
            config = RadarConfig.from_pretrained(pretrained_model_name_or_path, **hub_kwargs)
        if config.checkpoints:
            model = cls._from_checkpoint_layout(pretrained_model_name_or_path, config, checkpoint, hub_kwargs)
        else:
            if checkpoint is not None:
                raise ValueError(f"{pretrained_model_name_or_path} holds one set of weights, not named checkpoints")
            model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        # The tokenizer is a stock Qwen3 file, so no remote code is ever needed
        # for it; a weights-only directory just disables regenerate() while
        # forward() keeps working on pre-tokenized inputs.
        model.tokenizer = _load_tokenizer(
            pretrained_model_name_or_path, model.config, kwargs, padding_side="left"
        )
        return model

    @classmethod
    def _from_checkpoint_layout(cls, path, config: RadarConfig, checkpoint: str | None, hub_kwargs: dict):
        """Stock decoder weights plus one checkpoint's trained tensors, never a merged copy on disk."""
        from safetensors.torch import load_file
        from transformers.utils import cached_file
        from transformers.utils.hub import get_checkpoint_shard_files

        name = config.default_checkpoint if checkpoint is None else checkpoint
        if name not in config.checkpoints:
            raise ValueError(f"unknown checkpoint {name!r}; this export holds {list(config.checkpoints)}")
        # Built on the meta device, so no weight is initialized only to be overwritten.
        with torch.device("meta"):
            model = cls(config)
        base_kwargs = {key: value for key, value in hub_kwargs.items() if key != "revision"}
        base_kwargs["revision"] = config.base_model_revision
        # One weights file (Qwen3-0.6B), or the shards its index names (Qwen3-4B).
        files = [cached_file(config.base_model, BASE_WEIGHTS_FILE, _raise_exceptions_for_missing_entries=False, **base_kwargs)]
        if files[0] is None:
            index = cached_file(config.base_model, BASE_WEIGHTS_INDEX_FILE, **base_kwargs)
            files, _ = get_checkpoint_shard_files(config.base_model, index, **base_kwargs)
        # The stock files' lm_head is tied to embed_tokens, which PII-RADAR decodes with.
        state = {key: value for file in files for key, value in load_file(file).items() if key.startswith("model.")}
        trained = model._read_checkpoint(path, name, hub_kwargs)
        overlap = sorted(set(state) & set(trained))
        if overlap:
            raise ValueError(f"checkpoint {name} overrides frozen decoder tensors, e.g. {overlap[:3]}")
        model.load_state_dict({**state, **trained}, strict=True, assign=True)
        # Non-persistent buffers are not in any state dict; rebuild them off the meta device.
        model.model.rotary_emb = type(model.model.rotary_emb)(config=config.llm_config)
        model.checkpoint = name
        model._checkpoint_source = (str(path), hub_kwargs)
        return model.eval()

    def _read_checkpoint(self, path, name: str, hub_kwargs: dict) -> dict[str, Tensor]:
        from safetensors.torch import load_file
        from transformers.utils import cached_file

        return load_file(cached_file(path, f"{name}.safetensors", subfolder=CHECKPOINT_DIRECTORY, **hub_kwargs))

    @torch.no_grad()
    def load_checkpoint(self, name: str) -> None:
        """Swap in the trained tensors of another of ``config.checkpoints``; the frozen decoder stays."""
        if self._checkpoint_source is None:
            raise RuntimeError("load_checkpoint needs a model loaded from an export of several checkpoints")
        if name not in self.config.checkpoints:
            raise ValueError(f"unknown checkpoint {name!r}; this export holds {list(self.config.checkpoints)}")
        path, hub_kwargs = self._checkpoint_source
        trained = self._read_checkpoint(path, name, hub_kwargs)
        parameters = dict(self.named_parameters())
        current = {key for key in parameters if key.endswith(("lora_A", "lora_B")) or not key.startswith("model.")}
        if set(trained) != current:
            raise ValueError(f"checkpoint {name} does not hold the trained tensors of {self.checkpoint}")
        for key, value in trained.items():
            if parameters[key].shape != value.shape or parameters[key].dtype != value.dtype:
                raise ValueError(f"{key}: checkpoint {name} has {value.dtype}{tuple(value.shape)}")
            parameters[key].copy_(value)
        self.checkpoint = name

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

    def read_frames(self, ids: Sequence[int]) -> list[int]:
        """One span's per-frame argmax read back into its replacement, as the objective trained it."""
        if self.config.replacement_objective == LEFT_TO_RIGHT_OBJECTIVE:
            return read_left_to_right(ids, int(self.config.slot_token_id))
        return collapse_ctc(ids, int(self.config.slot_token_id))

    def expand_frames(self, states: Tensor) -> Tensor:
        """Expand ``[n, width]`` token states into ``[n * upsample_factor, width]`` CTC frames.

        Frames stay in token order: token ``i``'s frames occupy
        ``i * upsample_factor`` onward, which is what makes a span's frame
        block contiguous and its capacity proportional to its length.
        """
        return self.frame_expand(states).view(-1, self.config.llm_config.hidden_size)

    def _backbone(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Run the row through the decoder; return its token states.

        Positions count real tokens from the left of each row (``cummask - 1``),
        so left padding is invisible and the profile prefix shifts the document.
        """
        positions = attention_mask.long().cumsum(dim=1) - 1
        positions.masked_fill_(~attention_mask.bool(), 0)
        limit = getattr(self.config.llm_config, "max_position_embeddings", None)
        if limit is not None and int(attention_mask.sum(dim=1).max()) > int(limit):
            raise ValueError("document plus profile prefix exceeds the decoder position limit")
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=positions,
            use_cache=False,
        ).last_hidden_state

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
        """Gate, span, decode the frames of and splice the ``document`` positions of each row.

        Returns the :class:`RadarOutput` fields in document coordinates:
        ``document`` selects the columns after each row's profile.
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device
        pad_id = int(self.config.pad_token_id)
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
                replacement = self.read_frames(predicted[offset : offset + count])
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

    # -- rows --------------------------------------------------------------

    def document_mask(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """True at the columns after each row's first profile separator: the document, its EOS included.

        An unconditioned model's row is all document.
        """
        valid = attention_mask.bool()
        if not self.config.profile_conditioned:
            return valid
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

    def _profile_texts(self, entry) -> list[str]:
        """The rendered profiles of one prefix: a profile, or a list of them, one per person."""
        people = list(entry) if isinstance(entry, (list, tuple)) else [entry]
        return [self.format_profile(profile) if isinstance(profile, Mapping) else str(profile) for profile in people]

    def tokenize_profiles(self, profiles: Sequence[Any]) -> list[list[int]]:
        """Decoder ids of each prefix, closed by the separator: the prefix the model was trained on.

        A prefix is one profile, or a list of ``config.prefix_profiles``
        profiles, one per person in order of first mention, written one per
        line and tokenized together.  Mappings are rendered with
        :meth:`format_profile`.  A profile whose text tokenizes to the separator
        itself is refused, because the model splits the row on its first
        occurrence; in a several-profile prefix, so is one holding a newline.
        """
        if self.tokenizer is None:
            raise RuntimeError("tokenize_profiles needs the tokenizer; load the model with from_pretrained")
        lines = int(self.config.prefix_profiles)
        texts = []
        for index, entry in enumerate(profiles):
            people = self._profile_texts(entry)
            if len(people) != lines:
                raise ValueError(f"prefix {index} holds {len(people)} profiles; this PII-RADAR model reads {lines}, one per person")
            if lines > 1 and any(PROFILE_PREFIX_SEPARATOR in text for text in people):
                raise ValueError(f"a profile of prefix {index} holds a newline, which separates the profiles")
            texts.append(PROFILE_PREFIX_SEPARATOR.join(people))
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

    def _sample_profile_texts(
        self, n: int, *, required_fields: Sequence[str] | None = None, generator: torch.Generator | None = None
    ) -> list[str]:
        """``n`` pool profiles as the text they render, to be tokenized inside a several-profile prefix."""
        rows = self.sample_profile_ids(n, required_fields=required_fields, generator=generator)
        return self.tokenizer.batch_decode([row[:-1] for row in rows], clean_up_tokenization_spaces=False)

    # -- regeneration ------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        copy_thr: float | None = None,
    ) -> RadarOutput:
        """Regenerate the documents of ``[profile, EOS, document, EOS]`` rows.

        ``input_ids`` may be padded on either side (``attention_mask`` marks
        real tokens); outputs are right-padded and cover the document only.
        An unconditioned model reads ``[document, EOS]`` rows, and its
        ``profile_ids`` are empty.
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
        return RadarOutput(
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
    ) -> RadarOutput:
        """Regenerate raw documents.

        Either pass ``profiles`` (one ``key:value; key:value`` string or field
        mapping per document) or set ``sample_profiles=True`` to draw profiles
        from the training pool, optionally requiring fields.  Both at once, or
        neither, is an error.  An unconditioned model
        (``config.profile_conditioned`` false) takes neither.

        A model reading ``n = config.prefix_profiles > 1`` profiles takes, per
        document, one profile or a list of up to ``n`` (one per person, in
        order of first mention: ``[[first, second]]`` for a single document);
        the lines left over are drawn from the pool.  ``sample_profiles=True``
        draws all ``n``, each stating ``required_fields``.
        """
        if self.tokenizer is None:
            raise RuntimeError("regenerate needs the tokenizer; load the model with from_pretrained")
        if isinstance(documents, str):
            documents = [documents]
        documents = list(documents)
        if not documents:
            raise ValueError("documents must not be empty")
        if not self.config.profile_conditioned:
            if profiles is not None or sample_profiles or required_fields is not None:
                raise ValueError("this PII-RADAR model is unconditioned: it reads the document alone and takes no profile")
            prefixes = [[] for _ in documents]
        elif sample_profiles:
            if profiles is not None:
                raise ValueError("sample_profiles=True draws profiles from the pool; do not pass profiles")
            lines = int(self.config.prefix_profiles)
            if lines == 1:
                prefixes = self.sample_profile_ids(len(documents), required_fields=required_fields, generator=generator)
            else:
                drawn = self._sample_profile_texts(lines * len(documents), required_fields=required_fields, generator=generator)
                prefixes = self.tokenize_profiles([drawn[row * lines : (row + 1) * lines] for row in range(len(documents))])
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
            prefixes = self.tokenize_profiles(self._fill_prefixes(profiles, generator))

        device = self.device
        pad_id = int(self.config.pad_token_id)
        rows = [[*prefix, *document] for prefix, document in zip(prefixes, self._tokenize_documents(documents))]
        batch_size = len(documents) if batch_size is None else max(1, int(batch_size))
        chunks: list[RadarOutput] = []
        for start in range(0, len(documents), batch_size):
            # Left-pad the rows, as in training.
            input_ids, attention_mask = _pad_rows(rows[start : start + batch_size], pad_id, device, left=True)
            chunks.append(self.forward(input_ids, attention_mask, copy_thr=copy_thr))
        return _merge_chunks(chunks, pad_id, self.tokenizer)

    def _fill_prefixes(self, profiles: Sequence[Any], generator: torch.Generator | None) -> list[Any]:
        """Each document's profiles, completed to ``config.prefix_profiles`` with pool draws."""
        lines = int(self.config.prefix_profiles)
        if lines == 1:
            return list(profiles)
        people = [self._profile_texts(entry) for entry in profiles]
        for index, given in enumerate(people):
            if not 1 <= len(given) <= lines:
                raise ValueError(f"document {index} has {len(given)} profiles; this PII-RADAR model reads 1 to {lines}, one per person")
        missing = sum(lines - len(given) for given in people)
        if not missing:
            return people
        drawn = iter(self._sample_profile_texts(missing, generator=generator))
        return [[*given, *(next(drawn) for _ in range(lines - len(given)))] for given in people]


__all__ = [
    "ATTENTION_MODES",
    "LEFT_TO_RIGHT_OBJECTIVE",
    "PROFILE_FIELDS",
    "PROFILE_PREFIX_SEPARATOR",
    "REPLACEMENT_OBJECTIVE",
    "REPLACEMENT_OBJECTIVES",
    "ProfilePool",
    "RadarOutput",
    "RadarConfig",
    "RadarModel",
    "collapse_ctc",
    "contiguous_spans",
    "read_left_to_right",
]
