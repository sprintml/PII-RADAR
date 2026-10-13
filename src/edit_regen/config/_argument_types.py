"""Dataclass-based argument containers for Edit ReGen."""

from __future__ import annotations

import math
from dataclasses import dataclass

from transformers import TrainingArguments as HFTrainingArguments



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
    """Trainability selection for ReGen."""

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
    # ReGen: what a position attends to. `bidirectional` is the recipe; `causal`
    # is the stock decoder's mask, the ablation in which a token's gate and
    # frames see only the profile and the document up to that token.
    attention_mode: str = "bidirectional"
    # ReGen: how a span's frames are read against its replacement. `ctc` is
    # PAD-blank CTC over them; `left_to_right_ce` writes the replacement from
    # the span's first frame on, PAD in the frame after its last token as the
    # stop, and trains each of those frames with cross entropy.
    replacement_objective: str = "ctc"
    # Text-conditioned ReGen: target profiles in a row's prefix, one per line,
    # profile k for the document's k-th person. The caches are built with the
    # same count, and the evaluation datasets prepend that many.
    prefix_profiles: int = 1

    def validate(self) -> None:
        if not self.model_name_or_path:
            raise ValueError("model_name_or_path must be configured")
        if not self.llm_name:
            raise ValueError("llm_name must be configured")
        if self.attn_implementation != "sdpa":
            raise ValueError("Standalone Edit ReGen requires native SDPA")
        self.validate_upsample_factor()
        if self.attention_mode not in {"bidirectional", "causal"}:
            raise ValueError("attention_mode must be 'bidirectional' or 'causal'")
        if self.replacement_objective not in {"ctc", "left_to_right_ce"}:
            raise ValueError("replacement_objective must be 'ctc' or 'left_to_right_ce'")
        if isinstance(self.prefix_profiles, bool) or int(self.prefix_profiles) < 1:
            raise ValueError("prefix_profiles must be a positive integer")
        self.prefix_profiles = int(self.prefix_profiles)

    def validate_upsample_factor(self) -> None:
        if isinstance(self.upsample_factor, bool) or int(self.upsample_factor) < 1:
            raise ValueError("upsample_factor must be a positive integer")
        self.upsample_factor = int(self.upsample_factor)


@dataclass
class TextDataArguments:
    """Dataset selection shared by training and evaluation."""

    tasks: str | list[str] | None = None
    eval_tasks: str | list[str] | None = None
    eval_num_samples: int | None = None
    # ReGen: held-out rows with an inserted IP address each, whose gold
    # `ip_address` spans the in-loop validation decodes whole into
    # `valid_replace/IP_token_error_rate`.
    ip_eval_tasks: str | list[str] | None = None
    # ReGen: the mixture the run trains on (`data.contracts.MIXTURES`). It is
    # what every validation and evaluation benchmark scores as an edit, and the
    # profile schema they condition on; the template caches record theirs and
    # refuse a run that names another.
    mixture: str = "v7"
    is_test: bool = False
    pack_conversations: bool = False

    def validate(self) -> None:
        if isinstance(self.tasks, str):
            if not self.tasks.strip():
                raise ValueError("data_args.tasks must contain at least one task")
        elif isinstance(self.tasks, list):
            if not self.tasks or any(
                not isinstance(task, str) or not task.strip() for task in self.tasks
            ):
                raise ValueError("data_args.tasks must contain non-empty task names")
        else:
            raise ValueError("data_args.tasks must be a task name or list of names")
        for name in ("eval_tasks", "ip_eval_tasks"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, str):
                if not value.strip():
                    raise ValueError(f"{name} must contain at least one task")
            elif isinstance(value, list):
                if not value or any(
                    not isinstance(task, str) or not task.strip() for task in value
                ):
                    raise ValueError(f"{name} must contain non-empty task names")
            else:
                raise ValueError(f"{name} must be a task name or list of names")
        if self.eval_num_samples is not None:
            if (
                isinstance(self.eval_num_samples, bool)
                or int(self.eval_num_samples) <= 0
            ):
                raise ValueError("eval_num_samples must be a positive integer")
            self.eval_num_samples = int(self.eval_num_samples)
        if self.pack_conversations:
            raise ValueError("Standalone Edit ReGen supports unpacked text only")
        from src.edit_regen.data.contracts import MIXTURES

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
    # ReGen: the in-loop detection validation -- the gate scored on the
    # AI4Privacy benchmark, which selects the checkpoint -- and its cadence and
    # sample count.
    replacement_eval_steps: int = 100
    replacement_eval_samples: int = 512
    prediction_logging_steps: int | None = None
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
    # Profile LM: the in-loop sampling validation. Held-out loss comes from the
    # ordinary HF eval loop; these knobs drive the generation cohort that is
    # scored for validity, diversity and memorization, and the reference cohort
    # every one of those rates is reported next to.
    generation_eval_steps: int = 1000
    generation_eval_samples: int = 512
    generation_reference_samples: int = 20000
    generation_max_new_tokens: int = 384
    generation_temperature: float = 1.0
    generation_top_p: float = 1.0
    generation_top_k: int = 0
    generation_seed: int = 7919
    generation_format_inventories: list[str] | None = None

    def validate_regen_loss_weights(self) -> None:
        for name in ("lambda_copy", "lambda_edit", "lambda_token"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, value)

    def validate_prediction_logging(self) -> None:
        """Validate the optional optimizer-step cadence for prediction tables."""
        steps = self.prediction_logging_steps
        if steps is None:
            return
        if isinstance(steps, bool) or int(steps) <= 0:
            raise ValueError("prediction_logging_steps must be a positive integer")
        self.prediction_logging_steps = int(steps)

    def validate_profile_lm_generation(self) -> None:
        """Validate the profile LM's in-loop sampling knobs."""
        for name in (
            "generation_eval_steps",
            "generation_eval_samples",
            "generation_reference_samples",
            "generation_max_new_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, int(value))
        temperature = float(self.generation_temperature)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("generation_temperature must be finite and positive")
        self.generation_temperature = temperature
        top_p = float(self.generation_top_p)
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("generation_top_p must lie in (0, 1]")
        self.generation_top_p = top_p
        # 0 disables the cut, which is what pure sampling wants: diversity and
        # marginal fidelity are only meaningful at the learned distribution.
        top_k = self.generation_top_k
        if isinstance(top_k, bool) or int(top_k) < 0:
            raise ValueError("generation_top_k must be a non-negative integer")
        self.generation_top_k = int(top_k)
        if isinstance(self.generation_seed, bool):
            raise ValueError("generation_seed must be an integer")
        self.generation_seed = int(self.generation_seed)
        if self.generation_format_inventories is not None:
            paths = self.generation_format_inventories
            if isinstance(paths, (str, bytes)) or not all(
                isinstance(path, str) and path.strip() for path in paths
            ):
                raise ValueError(
                    "generation_format_inventories must be a list of non-empty paths"
                )
            self.generation_format_inventories = [str(path) for path in paths]

    def resolve_gradient_accumulation(self, world_size: int | None = None) -> None:
        """Derive accumulation from the configured effective global batch."""
        import os

        if self.global_train_batch_size is None:
            return
        target = self.global_train_batch_size
        if isinstance(target, bool) or int(target) <= 0:
            raise ValueError("global_train_batch_size must be a positive integer")
        target = int(target)
        if world_size is None:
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
            "ReGenTrainer",
            "ProfileConditionedReGenTrainer",
            "ProfileLMTrainer",
        }:
            raise ValueError(f"Unknown trainer_class={self.trainer_class!r}")
        self.validate_regen_loss_weights()
        self.validate_prediction_logging()
        if self.stop_at_step is not None:
            if isinstance(self.stop_at_step, bool) or int(self.stop_at_step) <= 0:
                raise ValueError("stop_at_step must be a positive integer")
            self.stop_at_step = int(self.stop_at_step)
        for name in ("replacement_eval_steps", "replacement_eval_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, int(value))
        self.resolve_gradient_accumulation()
        for name in (
            "decoder_lora_weight_decay",
            "copy_gate_weight_decay",
            "frame_expand_weight_decay",
            "full_decoder_weight_decay",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, value)
        self.validate_profile_lm_generation()
        for name in (
            "decoder_lora_learning_rate",
            "copy_gate_learning_rate",
            "frame_expand_learning_rate",
            "full_decoder_learning_rate",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, value)
