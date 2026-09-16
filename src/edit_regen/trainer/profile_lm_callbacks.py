"""In-loop sampling validation for the autoregressive profile LM.

Held-out loss comes from the ordinary Hugging Face evaluation loop; what it
cannot tell you is whether the samples are profiles at all.  Every
``generation_eval_steps`` steps rank zero draws a cohort from the ``[BOS]``
prompt at the configured temperature and scores it for validity, per-field
diversity and memorization against a fixed cohort of *real* held-out profiles.

The reference cohort is built once, from the same validation split and through
the same checkers, and is reported beside every rate it calibrates: a mined
format inventory that simply does not cover a field would otherwise read as a
model failure rather than as the inventory's own coverage ceiling.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from src.edit_regen.evaluation.generation import DEFAULT_NEAR_COLLISION_THRESHOLD
from src.edit_regen.evaluation.profile_lm import (
    build_reference_cohort,
    load_format_scorer,
    sample_profile_token_ids,
    score_generations,
)
from src.edit_regen.runtime.distributed import main_process_call

from .reporting import log_validation_metrics, profile_lm_validation_logs


class ProfileLMGenerationValidationCallback(TrainerCallback):
    """Sample profiles on rank zero, score them, and report under ``eval*``."""

    def __init__(
        self,
        *,
        validation_dataset,
        profile_keys,
        every: int,
        samples: int,
        reference_samples: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        format_inventories=None,
        near_collision_threshold: int = DEFAULT_NEAR_COLLISION_THRESHOLD,
    ) -> None:
        if int(every) <= 0:
            raise ValueError("generation_eval_steps must be positive")
        self.trainer = None
        self.validation_dataset = validation_dataset
        self.profile_keys = tuple(profile_keys)
        self.every = int(every)
        self.samples = int(samples)
        self.reference_samples = int(reference_samples)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.near_collision_threshold = int(near_collision_threshold)
        # Loaded here so a missing inventory fails before the first step
        # rather than at the first validation, hours in.
        self.scorer = load_format_scorer(format_inventories)
        self._cohort: tuple[Any, Any, list] | None = None
        self._last_step: int | None = None
        self._force_validation = False

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self._last_step:
            return control
        due = state.global_step == 1 or state.global_step % self.every == 0
        if not self._force_validation and not due:
            return control
        self._last_step = state.global_step
        main_process_call(lambda: self._validate(args, state), device=args.device)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self._force_validation = True
        return self.on_step_end(args, state, control, **kwargs)

    def _model(self):
        if self.trainer is None:
            raise RuntimeError(f"{type(self).__name__} needs its trainer")
        return self.trainer.accelerator.unwrap_model(self.trainer.model)

    def _reference(self, tokenizer):
        if self._cohort is None:
            self._cohort = build_reference_cohort(
                self.validation_dataset,
                tokenizer,
                profile_keys=self.profile_keys,
                count=self.reference_samples,
                near_collision_threshold=self.near_collision_threshold,
            )
        return self._cohort

    def _validate(self, args, state) -> dict[str, Any]:
        trainer = self.trainer
        tokenizer = trainer.processing_class
        model = self._model()
        started = time.monotonic()
        reference, collisions, reference_profiles = self._reference(tokenizer)
        samples = sample_profile_token_ids(
            model,
            tokenizer,
            count=self.samples,
            batch_size=int(args.per_device_eval_batch_size),
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            # Keyed by the step, so two validations of the same model differ
            # while a rerun of the same run reproduces them.
            seed=self.seed + int(state.global_step),
            device=args.device,
        )
        result = score_generations(
            samples,
            tokenizer,
            profile_keys=self.profile_keys,
            reference=reference,
            collisions=collisions,
            reference_profiles=reference_profiles,
            scorer=self.scorer,
            near_collision_threshold=self.near_collision_threshold,
        )
        result.update(
            {
                "scope": "profile-lm-generation-validation",
                "elapsed_seconds": time.monotonic() - started,
                "step": state.global_step,
                "epoch": state.epoch,
                "split": "validation",
                "sampling": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": self.top_k,
                    "max_new_tokens": self.max_new_tokens,
                },
            }
        )
        with (Path(args.output_dir) / "validation.jsonl").open("a") as handle:
            handle.write(json.dumps(result) + "\n")
        log_validation_metrics(
            trainer=trainer,
            values=profile_lm_validation_logs(result),
            step=state.global_step,
        )
        return {}


__all__ = ["ProfileLMGenerationValidationCallback"]
