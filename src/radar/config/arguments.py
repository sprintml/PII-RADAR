"""The validated argument dataclasses PII-RADAR commands are built from, and the paths they resolve against."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from transformers import TrainingArguments as HFTrainingArguments

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config" / "pii-radar"

# The decoder tokenizer every profile cache is built with. Pinned so a cache
# and the model that reads it cannot drift apart silently.
QWEN_REPOSITORY = "Qwen/Qwen3-0.6B"
QWEN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

# The ``llm_name`` prefixes of the PII-RADAR architectures, which carry the PII-RADAR
# heads and train with their own trainer.
RADAR_LLM_PREFIXES = ("non_conditioned_radar_", "text_profile_conditioned_radar_")


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _non_negative_float(value, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _positive_float(value, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _check_task_names(name: str, value) -> None:
    """Require one non-empty task name or a non-empty list of them."""
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{name} must contain at least one task")
    elif isinstance(value, list):
        if not value or any(not isinstance(task, str) or not task.strip() for task in value):
            raise ValueError(f"{name} must contain non-empty task names")
    else:
        raise ValueError(f"{name} must be a task name or list of names")


@dataclass
class DecoderLoRAConfig:
    """Native FP32 LoRA topology for the frozen Qwen decoder."""

    rank: int = 0
    alpha: float = 8.0
    dropout: float = 0.0
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    def validate(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise ValueError("rank must be a non-negative integer")
        if self.rank < 0:
            raise ValueError("rank must be a non-negative integer")
        self.alpha = float(self.alpha)
        self.dropout = float(self.dropout)
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if self.dropout != 0.0:
            raise ValueError("decoder LoRA dropout must be zero")
        self.targets = tuple(self.targets)
        if self.targets != ("q_proj", "k_proj", "v_proj", "o_proj"):
            raise ValueError("decoder LoRA targets must be q/k/v/o projections")


@dataclass
class TrainableComponentsConfig:
    """Trainability selection for PII-RADAR."""

    components: tuple[str, ...] = ("loras", "copy_gate", "frame_expand")

    def validate(self) -> None:
        self.components = tuple(self.components)
        allowed = {"loras", "full_decoder", "copy_gate", "frame_expand"}
        unknown = sorted(set(self.components) - allowed)
        if unknown:
            raise ValueError(f"Unknown trainable components: {unknown}")
        if len(set(self.components)) != len(self.components):
            raise ValueError("trainable components must not contain duplicates")
        # Both decoder treatments claim the same weights: ``loras`` trains the
        # adapters, ``full_decoder`` trains everything dense.
        decoder = sorted({"loras", "full_decoder"} & set(self.components))
        if len(decoder) > 1:
            raise ValueError(f"decoder treatments are mutually exclusive: {decoder}")


@dataclass
class TextModelArguments:
    """Text architecture, pretrained model, and optional fine-tuned state."""

    model_name_or_path: str | None = None
    revision: str | None = None
    llm_name: str | None = None
    pretrained_ckpt_path: str | None = None
    trust_remote_code: bool = False
    attn_implementation: str = "sdpa"
    # CTC frames per source token. The backbone runs at one position per
    # token; frame_expand turns each token state into this many frames, and a
    # replacement is decoded with PAD-blank CTC from its span's frames, so it
    # may be up to this many times longer than the span. The caches are built
    # to the same bound.
    upsample_factor: int = 2
    # PII-RADAR: what a position attends to. `bidirectional` is the recipe; `causal`
    # is the stock decoder's mask, the ablation in which a token's gate and
    # frames see only the profile and the document up to that token.
    attention_mode: str = "bidirectional"
    # PII-RADAR: how a span's frames are read against its replacement. `ctc` is
    # PAD-blank CTC over them; `left_to_right_ce` writes the replacement from
    # the span's first frame on, PAD in the frame after its last token as the
    # stop, and trains each of those frames with cross entropy.
    replacement_objective: str = "ctc"
    # Text-conditioned PII-RADAR: target profiles in a row's prefix, one per line,
    # profile k for the document's k-th person. The caches are built with the
    # same count, and the evaluation datasets prepend that many.
    prefix_profiles: int = 1

    def validate(self) -> None:
        if not self.model_name_or_path:
            raise ValueError("model_name_or_path must be configured")
        if not self.llm_name:
            raise ValueError("llm_name must be configured")
        if self.attn_implementation != "sdpa":
            raise ValueError("Standalone PII-RADAR requires native SDPA")
        self.upsample_factor = _positive_int(self.upsample_factor, "upsample_factor")
        if self.attention_mode not in {"bidirectional", "causal"}:
            raise ValueError("attention_mode must be 'bidirectional' or 'causal'")
        if self.replacement_objective not in {"ctc", "left_to_right_ce"}:
            raise ValueError("replacement_objective must be 'ctc' or 'left_to_right_ce'")
        self.prefix_profiles = _positive_int(self.prefix_profiles, "prefix_profiles")


@dataclass
class TextDataArguments:
    """Dataset selection shared by training and evaluation."""

    tasks: str | list[str] | None = None
    eval_tasks: str | list[str] | None = None
    eval_num_samples: int | None = None
    # PII-RADAR: held-out rows with an inserted IP address each, whose gold
    # `ip_address` spans the in-loop validation decodes whole into
    # `valid_replace/IP_token_error_rate`.
    ip_eval_tasks: str | list[str] | None = None
    # PII-RADAR: the mixture the run trains on (`data.contracts.MIXTURES`). It is
    # what every validation and evaluation benchmark scores as an edit, and the
    # profile schema they condition on; the template caches record theirs and
    # refuse a run that names another.
    mixture: str = "v7"
    is_test: bool = False
    pack_conversations: bool = False

    def validate(self) -> None:
        _check_task_names("data_args.tasks", self.tasks)
        for name in ("eval_tasks", "ip_eval_tasks"):
            value = getattr(self, name)
            if value is not None:
                _check_task_names(name, value)
        if self.eval_num_samples is not None:
            self.eval_num_samples = _positive_int(self.eval_num_samples, "eval_num_samples")
        if self.pack_conversations:
            raise ValueError("Standalone PII-RADAR supports unpacked text only")
        # Imported here: `data` imports this package at module scope.
        from src.radar.data.contracts import MIXTURES

        if self.mixture not in MIXTURES:
            raise ValueError(
                f"data.mixture={self.mixture!r} is not one of {sorted(MIXTURES)}")


@dataclass
class TextTrainingArguments(HFTrainingArguments):
    """Hugging Face training arguments plus project-specific settings."""

    optim: str = "adamw_torch_fused"
    remove_unused_columns: bool = False
    cache_dir: str | None = None
    trainer_class: str = "auto"
    global_train_batch_size: int | None = None
    lambda_copy: float = 1.0
    lambda_edit: float = 1.0
    lambda_token: float = 1.0
    # PII-RADAR: the in-loop detection validation -- the gate scored on the
    # AI4Privacy benchmark, which selects the checkpoint -- and its cadence and
    # sample count.
    replacement_eval_steps: int = 100
    replacement_eval_samples: int = 512
    # Stop at this optimizer step while keeping the full run's schedule and
    # data order (unlike max_steps, which also shortens the schedule).
    stop_at_step: int | None = None
    decoder_lora_learning_rate: float = 3e-4
    decoder_lora_weight_decay: float = 0.01
    copy_gate_learning_rate: float | None = None
    copy_gate_weight_decay: float = 0.0
    frame_expand_learning_rate: float | None = None
    frame_expand_weight_decay: float = 0.0
    full_decoder_learning_rate: float | None = None
    full_decoder_weight_decay: float = 0.01

    def validate_radar_loss_weights(self) -> None:
        for name in ("lambda_copy", "lambda_edit", "lambda_token"):
            setattr(self, name, _non_negative_float(getattr(self, name), name))

    def _resolve_gradient_accumulation(self) -> None:
        """Derive accumulation from the configured effective global batch."""
        if self.global_train_batch_size is None:
            return
        target = _positive_int(self.global_train_batch_size, "global_train_batch_size")
        try:
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
        except ValueError as error:
            raise ValueError("WORLD_SIZE must be a positive integer") from error
        if world_size <= 0:
            raise ValueError("WORLD_SIZE must be a positive integer")
        micro_batch = int(self.per_device_train_batch_size) * world_size
        if target % micro_batch:
            raise ValueError(
                "global_train_batch_size must be divisible by "
                "per_device_train_batch_size * WORLD_SIZE; "
                f"got {target} and {micro_batch}"
            )
        self.global_train_batch_size = target
        self.gradient_accumulation_steps = target // micro_batch

    def validate_text(self) -> None:
        if self.trainer_class not in {
            "auto",
            "Trainer",
            "RadarTrainer",
            "ProfileConditionedRadarTrainer",
        }:
            raise ValueError(f"Unknown trainer_class={self.trainer_class!r}")
        self.validate_radar_loss_weights()
        if self.stop_at_step is not None:
            self.stop_at_step = _positive_int(self.stop_at_step, "stop_at_step")
        for name in ("replacement_eval_steps", "replacement_eval_samples"):
            setattr(self, name, _positive_int(getattr(self, name), name))
        self._resolve_gradient_accumulation()
        for name in (
            "decoder_lora_weight_decay",
            "copy_gate_weight_decay",
            "frame_expand_weight_decay",
            "full_decoder_weight_decay",
        ):
            setattr(self, name, _non_negative_float(getattr(self, name), name))
        for name in (
            "decoder_lora_learning_rate",
            "copy_gate_learning_rate",
            "frame_expand_learning_rate",
            "full_decoder_learning_rate",
        ):
            if getattr(self, name) is not None:
                setattr(self, name, _positive_float(getattr(self, name), name))
