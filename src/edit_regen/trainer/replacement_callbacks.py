"""In-loop validation for span replacement, on rank zero at a fixed cadence.

The span objective has no aligned token targets, so the Hugging Face
evaluation loop cannot score it. :class:`ReplacementValidationCallback` runs
the detection benchmark, selects the saved checkpoint on it, and records the
replacement diagnostic beside it. Both land in ``validation.jsonl`` in full
and in W&B as the ``valid_detect``/``valid_replace`` metric groups; only a
collapse warning reaches the console. Detection is scored over the PII the
editor targets -- the benchmark's other annotated types are PII it is trained
to copy, reported as off-target edits instead of missed ones.

:class:`ReplacementWarmupValidationCallback` is the replacement warmup's:
its gate is frozen, so it scores the gold-span diagnostic alone, per profile
field, on the paired validation split, under the ``eval`` group, and selects
nothing.

Rank zero does the work inside :func:`main_process_call`, so peers wait there
rather than entering the next backward pass, and a reporting failure reaches
every rank instead of stranding them at a later collective.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from src.edit_regen.data.contracts import TEN_M_IDENTIFIER_FIELDS
from src.edit_regen.evaluation.profile_reconstruction.formats import InventoryScorer
from src.edit_regen.evaluation.regen.gate import (
    VALIDATION_TASK,
    evaluate_gate_model,
    load_gate_dataset,
)
from src.edit_regen.evaluation.regen.replacement import (
    evaluate_gold_span_replacement,
)
from src.edit_regen.models.checkpoints import save_model_checkpoint
from src.edit_regen.runtime.distributed import main_process_call
from src.edit_regen.trainer.reporting import (
    log_validation_metrics,
    replacement_validation_logs,
    warmup_validation_logs,
)

# An all-edit classifier can score well on a PII-dense benchmark. It is still a
# failed detector and must never replace a useful checkpoint.
DEGENERATE_FPR = 0.98
DEGENERATE_RECALL = 0.005
EMPTY_REPLACEMENT_FRACTION = 0.98
# Grace periods: a transient collapse in the first few hundred steps of a
# one-epoch run is not worth warning about.
GATE_GRACE_STEPS = 100
REPLACEMENT_GRACE_STEPS = 200
CONSECUTIVE_BAD_VALIDATIONS = 2
MONITOR_THRESHOLDS = (0.25, 0.35, 0.5, 0.65, 0.75)

_BROADCAST_STATE = (
    "best_f1",
    "bad_gate_count",
    "bad_replacement_count",
    "last_health",
    "quality_warnings",
)


def replacement_metadata(model) -> dict[str, Any]:
    """Describe the objective a checkpoint was trained under (the sidecar contract)."""
    return {
        "objective": "single-pass-expanded-ctc-v1",
        "upsample_factor": int(model.upsample_factor),
        "blank_token_id": int(model.slot_token_id),
        "decoder": "greedy-ctc-collapse",
    }


def _compact(row: dict[str, Any]) -> dict[str, Any]:
    per_type = ("pii_type_metrics", "off_target_metrics")
    return {key: value for key, value in row.items() if key not in per_type}


class _PeriodicValidationCallback(TrainerCallback):
    """Run ``_validate`` on rank zero at step 1, every ``every`` steps, and at the end.

    ``_validate`` returns the attributes to broadcast back onto every rank, so
    state that decides later behaviour (a best score, a warning count) stays
    identical across ranks.
    """

    def __init__(self, *, paired_dataset, every: int, samples: int) -> None:
        if int(every) <= 0 or int(samples) <= 0:
            raise ValueError("Validation cadence and sample count must be positive")
        self.every = int(every)
        self.samples = int(samples)
        self.paired_dataset = paired_dataset
        self.trainer = None
        self._last_step: int | None = None
        self._force_validation = False

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self._last_step:
            return control
        due = state.global_step == 1 or state.global_step % self.every == 0
        if not self._force_validation and not due:
            return control
        self._last_step = state.global_step
        values = main_process_call(
            lambda: self._validate(args, state), device=args.device
        )
        for key, value in values.items():
            setattr(self, key, value)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self._force_validation = True
        return self.on_step_end(args, state, control, **kwargs)

    def _model(self):
        if self.trainer is None:
            raise RuntimeError(f"{type(self).__name__} needs its trainer")
        return self.trainer.accelerator.unwrap_model(self.trainer.model)

    def _validate(self, args, state) -> dict[str, Any]:
        raise NotImplementedError


class ReplacementValidationCallback(_PeriodicValidationCallback):
    """Validate detection, select the checkpoint, and warn on collapse."""

    def __init__(
        self,
        data_args,
        *,
        paired_dataset,
        every: int,
        samples: int,
        diagnostic_samples: int = 32,
        replacement: bool = True,
    ) -> None:
        super().__init__(paired_dataset=paired_dataset, every=every, samples=samples)
        self.data_args = data_args
        # A detection-only run leaves frame_expand at its identities, so the
        # CTC diagnostic would score a head nothing trains -- and its empty-span
        # collapse warning would fire on every validation for the whole run.
        self.replacement = bool(replacement)
        self.diagnostic_samples = int(diagnostic_samples)
        self.best_f1 = -1.0
        self.bad_gate_count = 0
        self.bad_replacement_count = 0
        self.last_health: dict[str, Any] | None = None
        self.quality_warnings: list[dict[str, Any]] = []

    def _validate(self, args, state) -> dict[str, Any]:
        trainer = self.trainer
        model = self._model()
        if not hasattr(self, "dataset"):
            self.dataset, self.collator = load_gate_dataset(
                self.data_args,
                trainer.processing_class,
                model.encoder_tokenizer,
                task=VALIDATION_TASK,
                num_samples=self.samples,
                profile_prefix=bool(getattr(model, "profile_prefix", False)),
            )
        result = evaluate_gate_model(
            model=model, dataset=self.dataset, collator=self.collator,
            device=args.device, batch_size=args.per_device_train_batch_size,
            thresholds=MONITOR_THRESHOLDS, show_progress=False,
        )
        diagnostic = None
        if self.replacement:
            diagnostic = evaluate_gold_span_replacement(
                model=model, dataset=self.paired_dataset,
                collator=trainer.data_collator, device=args.device,
                num_samples=self.diagnostic_samples,
                batch_size=args.per_device_train_batch_size,
            )
            result["ctc_diagnostic"] = diagnostic
        result.update(
            {"step": state.global_step, "epoch": state.epoch, "split": "validation"}
        )

        root = Path(args.output_dir)
        fixed = next(
            row for row in result["thresholds"] if row["copy_threshold"] == 0.5
        )
        gate_collapsed = (
            fixed["fpr"] >= DEGENERATE_FPR or fixed["recall"] <= DEGENERATE_RECALL
        )
        empty_replacements = (
            diagnostic is not None
            and diagnostic["empty_span_fraction"] >= EMPTY_REPLACEMENT_FRACTION
        )
        self.last_health = {
            "step": state.global_step,
            "gate_degenerate_at_fixed_threshold": gate_collapsed,
            "replacement_all_empty": empty_replacements,
        }
        eligible = [
            row for row in result["thresholds"]
            if row["fpr"] < DEGENERATE_FPR and row["recall"] > DEGENERATE_RECALL
        ]
        result["health"] = self.last_health
        result["eligible_for_detection_selection"] = bool(eligible)
        with (root / "validation.jsonl").open("a") as handle:
            handle.write(json.dumps(result) + "\n")
        log_validation_metrics(
            trainer=trainer,
            values=replacement_validation_logs(result),
            step=state.global_step,
        )

        selected = max(eligible, key=lambda row: row["f1"]) if eligible else None
        if selected is not None and selected["f1"] > self.best_f1:
            self.best_f1 = selected["f1"]
            snapshot = root / "best_validation"
            save_model_checkpoint(model, snapshot)
            (snapshot / "replacement_objective.json").write_text(
                json.dumps(replacement_metadata(model), indent=2)
            )
            (snapshot / "selection.json").write_text(
                json.dumps(
                    {**result, "selected_threshold": selected["copy_threshold"]},
                    indent=2,
                )
            )

        self.bad_gate_count = (
            self.bad_gate_count + 1
            if gate_collapsed and state.global_step >= GATE_GRACE_STEPS
            else 0
        )
        self.bad_replacement_count = (
            self.bad_replacement_count + 1
            if empty_replacements and state.global_step >= REPLACEMENT_GRACE_STEPS
            else 0
        )
        if (
            self.bad_gate_count >= CONSECUTIVE_BAD_VALIDATIONS
            or self.bad_replacement_count >= CONSECUTIVE_BAD_VALIDATIONS
        ):
            warning = {
                "step": state.global_step,
                "epoch": state.epoch,
                "reason": "persistent gate or empty replacement collapse",
                "metrics": _compact(fixed),
                "empty_span_fraction": (
                    None if diagnostic is None else diagnostic["empty_span_fraction"]
                ),
            }
            self.quality_warnings.append(warning)
            with (root / "quality_warnings.jsonl").open("a") as handle:
                handle.write(json.dumps(warning) + "\n")
            print("QUALITY_WARNING " + json.dumps(warning), flush=True)
        return {key: getattr(self, key) for key in _BROADCAST_STATE}


class ReplacementWarmupValidationCallback(_PeriodicValidationCallback):
    """Score gold-span replacement per field on the paired split; select nothing.

    The warmup trains no gate, so detection would score a frozen head and its
    collapse rules would fire on every validation. What the stage is judged on
    is whether a span is rewritten into the conditioned value: exact text per
    field, token-length match, and mined-template validity of identifier
    values next to the gold values' own rate.
    """

    def __init__(self, *, paired_dataset, every: int, samples: int, format_inventories) -> None:
        super().__init__(paired_dataset=paired_dataset, every=every, samples=samples)
        # Loaded here so a missing inventory fails before the first step.
        self.scorer = InventoryScorer.load(
            *format_inventories, required_fields=TEN_M_IDENTIFIER_FIELDS
        )

    def _validate(self, args, state) -> dict[str, Any]:
        trainer = self.trainer
        model = self._model()
        started = time.monotonic()
        diagnostic = evaluate_gold_span_replacement(
            model=model, dataset=self.paired_dataset,
            collator=trainer.data_collator, device=args.device,
            num_samples=self.samples, batch_size=args.per_device_train_batch_size,
            scorer=self.scorer,
        )
        result = {
            "scope": "replacement-warmup-validation",
            "sample_count": min(self.samples, len(self.paired_dataset)),
            "elapsed_seconds": time.monotonic() - started,
            "step": state.global_step,
            "epoch": state.epoch,
            "split": "validation",
            "ctc_diagnostic": diagnostic,
        }
        with (Path(args.output_dir) / "validation.jsonl").open("a") as handle:
            handle.write(json.dumps(result) + "\n")
        log_validation_metrics(
            trainer=trainer,
            values=warmup_validation_logs(result),
            step=state.global_step,
        )
        return {}


__all__ = [
    "CONSECUTIVE_BAD_VALIDATIONS",
    "DEGENERATE_FPR",
    "DEGENERATE_RECALL",
    "EMPTY_REPLACEMENT_FRACTION",
    "MONITOR_THRESHOLDS",
    "ReplacementValidationCallback",
    "ReplacementWarmupValidationCallback",
    "replacement_metadata",
]
