"""Task-specific training reporting strategies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import torch
from torch import Tensor

from src.edit_regen.evaluation.regen.gate import eligible_thresholds


@dataclass(frozen=True)
class ReGenReportBatch:
    """Model inputs and outputs needed by the ReGen reporting strategy."""

    model_inputs: Mapping[str, Any]
    outputs: object
    copy_token_id: int | None
    token_loss: Tensor | None = None


_ReportBatchT = TypeVar("_ReportBatchT", contravariant=True)


class ReportingStrategy(Protocol[_ReportBatchT]):
    """Common lifecycle implemented by task-specific training reporters."""

    def should_capture(self, *, trainer, model) -> bool:
        """Return whether this forward pass should contribute reporting data."""

    def capture(
        self,
        *,
        trainer,
        model,
        batch: _ReportBatchT,
    ) -> None:
        """Consume the reporting projection of one training batch."""

    def flush(self, *, trainer, logs: dict[str, float]) -> None:
        """Add pending values to one Trainer log event."""


def _output_value(outputs: object, name: str):
    """Read one named model output from a mapping or output object."""
    if isinstance(outputs, Mapping):
        try:
            return outputs[name]
        except KeyError as error:
            raise ValueError(f"Model outputs do not contain {name!r}") from error
    try:
        return getattr(outputs, name)
    except AttributeError as error:
        raise ValueError(f"Model outputs do not expose {name!r}") from error


def _report_destinations(report_to) -> set[str]:
    """Normalize configured reporting integrations and discard disabled values."""
    destinations = (report_to,) if isinstance(report_to, str) else (report_to or ())
    return {
        str(destination).strip().lower()
        for destination in destinations
        if str(destination).strip().lower() not in {"", "none"}
    }


def _reporting_is_enabled(trainer, integration: str | None = None) -> bool:
    destinations = _report_destinations(getattr(trainer.args, "report_to", None))
    return bool(destinations) if integration is None else integration in destinations


class _DistributedTensorAccumulator:
    """Accumulate a fixed-shape tensor and reduce it once across all ranks."""

    def __init__(self) -> None:
        self._total: Tensor | None = None

    def add(self, values: Tensor) -> None:
        values = values.detach()
        if self._total is None:
            self._total = values.clone()
        else:
            self._total += values

    def reduce_and_reset(self, trainer) -> Tensor | None:
        total = self._total
        if total is None:
            return None
        reduced = trainer.accelerator.reduce(total, reduction="sum")
        self._total = None
        return reduced


class ReGenReportingStrategy:
    """Report component losses and gate rates for the ReGen objective.

    There is no story-aligned vocabulary distribution to decode prediction
    tables from: replacements are CTC-decoded from a span's expanded frames.
    The gate confusion is counted in the model's forward instead, at the fixed
    0.5 threshold the checkpoint-selection metrics use. The replacement loss is
    logged under its objective's name, ``ctc_loss`` unless the model reads its
    frames another way.
    """

    def __init__(self, token_loss_name: str = "ctc_loss") -> None:
        self._component_stats = _DistributedTensorAccumulator()
        self._gate_counts = _DistributedTensorAccumulator()
        self.token_loss_name = token_loss_name

    def should_capture(self, *, trainer, model) -> bool:
        # This does not check `report_to`: these three scalars and four
        # counters are the only training-time view of a run whose loss is
        # otherwise uninterpretable, and they are cheap enough to keep in
        # `trainer_state.json` with no W&B destination.
        del trainer
        return bool(model.training)

    def capture(self, *, trainer, model, batch: ReGenReportBatch) -> None:
        """Accumulate one ReGen microbatch for the next log event."""
        if not self.should_capture(trainer=trainer, model=model):
            return
        token_loss = (
            batch.token_loss
            if batch.token_loss is not None
            else _output_value(batch.outputs, "token_loss")
        )
        outputs = batch.outputs
        component_losses = torch.stack(
            (
                _output_value(outputs, "copy_loss").detach().mean(),
                _output_value(outputs, "edit_loss").detach().mean(),
                token_loss.detach().mean(),
            )
        ).float()
        self._component_stats.add(
            torch.cat((component_losses, component_losses.new_ones(1)))
        )
        # [true edit, false edit, missed edit, true copy] at threshold 0.5.
        self._gate_counts.add(_output_value(outputs, "counts").float())

    def flush(self, *, trainer, logs: dict[str, float]) -> None:
        """Reduce pending ReGen values into one training log event."""
        if "loss" not in logs:
            return

        component_stats = self._component_stats.reduce_and_reset(trainer)
        if component_stats is None:
            return
        component_means = component_stats[:3] / component_stats[3]
        logs.update({
            "copy_loss": component_means[0].item(),
            "edit_loss": component_means[1].item(),
            self.token_loss_name: component_means[2].item(),
        })

        gate_counts = self._gate_counts.reduce_and_reset(trainer)
        if gate_counts is None:
            return
        true_edit, false_edit, missed_edit, true_copy = gate_counts.tolist()
        logs.update({
            "gate_precision": true_edit / max(true_edit + false_edit, 1.0),
            "gate_recall": true_edit / max(true_edit + missed_edit, 1.0),
            "gate_fpr": false_edit / max(false_edit + true_copy, 1.0),
        })


# W&B lays panels out in sections named by the text before a metric's first
# slash, so every per-threshold, per-type or per-field family gets a prefix of
# its own and the aggregates keep the plain group name. One `eval/` group
# holding a hundred per-field panels is what these prefixes replace.
VALIDATION_DETECTION_PREFIX = "valid_detect"
VALIDATION_DETECTION_SWEEP_PREFIX = "valid_detect_sweep"
VALIDATION_DETECTION_PII_RECALL_PREFIX = "valid_detect_pii_recall"
VALIDATION_DETECTION_OFF_TARGET_PREFIX = "valid_detect_off_target"
VALIDATION_REPLACEMENT_PREFIX = "valid_replace"
# The held-out IP-inserted set (`data.ip_eval_tasks`): its gate rates, and each
# PII type's recall on it, IP and every other type alike.
VALIDATION_IP_DETECTION_PREFIX = "valid_ip_detect"
VALIDATION_IP_DETECTION_PII_RECALL_PREFIX = "valid_ip_detect_pii_recall"
# The gold-span rewrite on that set, per profile field.
VALIDATION_IP_REPLACEMENT_EXACT_PREFIX = "valid_ip_replace_exact"
VALIDATION_IP_REPLACEMENT_ERROR_PREFIX = "valid_ip_replace_token_error"

_GATE_RATE_KEYS = ("precision", "recall", "f1", "fpr")
# The counts a sweep row carries, which is exactly what `gate_rates` emits.
# Spans since detection is scored over whole PII; the two token counts are what
# `fpr` is a ratio of, and there is no such thing as a true-negative span.
_GATE_COUNT_KEYS = (
    "true_positives",
    "false_positives",
    "false_negatives",
    "pii_count",
    "false_positive_tokens",
    "true_negative_tokens",
)
_REPLACEMENT_KEYS = (
    "empty_span_fraction",
    "exact_span_rate",
    "blank_fraction",
    "output_target_length_ratio",
    "token_error_rate",
    "spans",
    "empty_spans",
    "exact_spans",
    "slots",
    "blank_slots",
    "target_tokens",
    "output_tokens",
    "edit_distance",
)


def replacement_validation_logs(result: Mapping[str, Any]) -> dict[str, float]:
    """Flatten one in-loop validation result into selectable metric groups.

    The gate sweep and the CTC diagnostic answer different questions -- whether
    the model found the spans, and whether it rewrote them -- so they are
    reported under separate prefixes instead of one flat namespace, and the
    W&B run selector can show either one alone. The per-threshold sweep, the
    per-type recall and the per-type off-target rates each get their own
    section beside the ``valid_detect`` aggregates.

    Detection is scored over the PII the editor targets. The benchmark also
    annotates types the profile schema has no field for, which the editor is
    trained to copy; ``valid_detect_off_target/<type>`` is how often the gate
    edits them anyway.
    """
    detection = f"{VALIDATION_DETECTION_PREFIX}/"
    sweep = f"{VALIDATION_DETECTION_SWEEP_PREFIX}/"
    pii_recall = f"{VALIDATION_DETECTION_PII_RECALL_PREFIX}/"
    off_target = f"{VALIDATION_DETECTION_OFF_TARGET_PREFIX}/"
    replacement = f"{VALIDATION_REPLACEMENT_PREFIX}/"
    rows = result["thresholds"]
    fixed = next(row for row in rows if row["copy_threshold"] == 0.5)
    # `best_*` is the same row the checkpoint selector would take, so it reads
    # the same eligibility bound: over a wide grid the all-edit end maximizes
    # F1 and is not a detector. It falls back to the raw rows only so a
    # collapsed gate still logs a curve to look at.
    best = max(eligible_thresholds(rows) or rows, key=lambda row: row["f1"])
    health = result["health"]
    # Absent on a detection-only run, which trains no frames to diagnose.
    diagnostic = result.get("ctc_diagnostic")

    logs = {
        f"{detection}sample_count": float(result["sample_count"]),
        f"{detection}elapsed_seconds": float(result["elapsed_seconds"]),
        f"{detection}eligible_for_selection": float(
            bool(result["eligible_for_detection_selection"])
        ),
        f"{detection}gate_degenerate": float(
            bool(health["gate_degenerate_at_fixed_threshold"])
        ),
        f"{detection}best_copy_threshold": float(best["copy_threshold"]),
    }
    for name in _GATE_RATE_KEYS:
        logs[f"{detection}{name}"] = float(fixed[name])
        logs[f"{detection}best_{name}"] = float(best[name])
    logs.update(
        {f"{detection}{name}": float(fixed[name]) for name in _GATE_COUNT_KEYS}
    )
    for row in rows:
        threshold = f"{float(row['copy_threshold']):g}"
        for name in _GATE_RATE_KEYS:
            logs[f"{sweep}{name}@{threshold}"] = float(row[name])
    for pii_type, type_metrics in fixed["pii_type_metrics"].items():
        logs[f"{pii_recall}{pii_type}"] = float(type_metrics["recall"])
    # PII the editor does not target: copy targets, so these are the part of
    # `fpr` that lands on annotated PII rather than on ordinary text.
    logs[f"{detection}off_target_edit_rate"] = float(fixed["off_target_edit_rate"])
    for pii_type, type_metrics in fixed["off_target_metrics"].items():
        logs[f"{off_target}{pii_type}"] = float(type_metrics["edit_rate"])

    if diagnostic is not None:
        logs[f"{replacement}all_empty"] = float(
            bool(health["replacement_all_empty"])
        )
        logs.update({
            f"{replacement}{name}": float(diagnostic[name])
            for name in _REPLACEMENT_KEYS
        })
    # The held-out IP set's gold IP spans, decoded whole
    # (`data.ip_eval_tasks`); absent when the run names none.
    ip = result.get("ip_diagnostic")
    if ip is not None:
        logs[f"{replacement}IP_token_error_rate"] = float(ip["token_error_rate"])
        for field, tally in ip.get("per_field", {}).items():
            logs[f"{VALIDATION_IP_REPLACEMENT_EXACT_PREFIX}/{field}"] = float(
                tally["exact_rate"])
            logs[f"{VALIDATION_IP_REPLACEMENT_ERROR_PREFIX}/{field}"] = float(
                tally["token_error_rate"])
    ip_detection = result.get("ip_detection")
    if ip_detection is not None:
        ip_prefix = f"{VALIDATION_IP_DETECTION_PREFIX}/"
        ip_fixed = next(row for row in ip_detection["thresholds"]
                        if row["copy_threshold"] == 0.5)
        logs[f"{ip_prefix}sample_count"] = float(ip_detection["sample_count"])
        for name in _GATE_RATE_KEYS:
            logs[f"{ip_prefix}{name}"] = float(ip_fixed[name])
        for pii_type, type_metrics in ip_fixed["pii_type_metrics"].items():
            logs[f"{VALIDATION_IP_DETECTION_PII_RECALL_PREFIX}/{pii_type}"] = float(
                type_metrics["recall"])
    return logs


PROFILE_LM_VALIDATION_PREFIX = "eval"
# One section per per-field family, named `eval_<metric>/<field>`.
PROFILE_LM_FIELD_METRICS = (
    "field_presence",
    "field_presence_reference",
    "field_unique",
    "field_entropy",
    "field_format",
    "field_format_reference",
    "field_distance",
)


def profile_lm_validation_logs(result: Mapping[str, Any]) -> dict[str, float]:
    """Flatten one profile-LM sampling validation into the ``eval*`` groups.

    The corpus is rendered with a per-profile key permutation, so the flag this
    run is judged on is ``unordered_strict_generation_valid``: the canonical
    ``strict_valid`` is zero by construction and is reported only as the
    diagnostic next to ``ordered_keys``, which says whether the model collapsed
    back onto schema order.

    Every rate that depends on an external checker is reported next to the same
    rate on a cohort of *real* held-out profiles -- ``format`` beside
    ``format_reference``, each field's presence beside the corpus's -- because
    a mined inventory that does not cover a field would otherwise read as a
    model failure rather than as the inventory's coverage ceiling.

    The aggregates land in ``eval/``; each per-field family is its own W&B
    section, ``eval_field_format/<field>``, ``eval_field_unique/<field>`` and
    so on, since W&B groups panels by the text before the first slash.
    """
    prefix = f"{PROFILE_LM_VALIDATION_PREFIX}/"
    per_field_prefix = {
        name: f"{PROFILE_LM_VALIDATION_PREFIX}_{name}/"
        for name in PROFILE_LM_FIELD_METRICS
    }
    generation = result["generation"]
    flags = generation["validity"]
    fields = generation["fields"]
    schema = generation.get("schema") or {}
    collisions = generation.get("collisions") or {}
    formats = result.get("format") or {}
    reference_formats = result.get("format_reference") or {}

    def flag(name: str) -> float:
        entry = flags.get(name)
        return float(entry["rate"]) if isinstance(entry, Mapping) else 0.0

    logs = {
        f"{prefix}sample_count": float(result["sample_count"]),
        f"{prefix}elapsed_seconds": float(result.get("elapsed_seconds", 0.0)),
        f"{prefix}unordered_strict_valid": flag("unordered_strict_generation_valid"),
        f"{prefix}reference_unordered_strict_valid": flag(
            "reference_unordered_strict_generation_valid"
        ),
        f"{prefix}unordered_complete_schema": flag("unordered_complete_schema"),
        f"{prefix}strict_valid": flag("strict_generation_valid"),
        f"{prefix}ordered_keys": flag("ordered_keys"),
        f"{prefix}syntax_valid": flag("syntax_valid"),
        f"{prefix}allowed_keys": flag("allowed_keys"),
        f"{prefix}unique_keys": flag("unique_keys"),
        f"{prefix}eos_valid": flag("eos_valid"),
        f"{prefix}schema_signature_support": float(
            schema.get("signature_support", 0)
        ),
    }
    for name in (
        "maximum_key_presence_absolute_difference",
        "maximum_signature_absolute_difference",
    ):
        if name in schema:
            logs[f"{prefix}{name}"] = float(schema[name])
    diversity = generation.get("diversity") or {}
    for name in ("uniqueness_rate", "largest_mode_frequency", "entropy_nats"):
        if name in diversity:
            logs[f"{prefix}profile_{name}"] = float(diversity[name])
    if collisions.get("evaluated"):
        logs.update({
            f"{prefix}collision_evaluated": float(collisions["evaluated"]),
            f"{prefix}exact_collision_rate": float(
                collisions["exact_full_profile_rate"]
            ),
            f"{prefix}near_collision_rate": float(collisions["near_collision_rate"]),
            f"{prefix}identifier_collision_rate": float(
                collisions["any_identifier_match_rate"]
            ),
        })
    for name, source in (
        ("", formats),
        ("_reference", reference_formats),
    ):
        for metric in ("template_rate", "relaxed_template_rate", "semantic_rate"):
            value = source.get(f"format/{metric}")
            if value is not None:
                logs[f"{prefix}format_{metric}{name}"] = float(value)

    for field, summary in sorted(fields.items()):
        logs[f"{per_field_prefix['field_presence']}{field}"] = float(
            summary["presence_rate"]
        )
        logs[f"{per_field_prefix['field_unique']}{field}"] = float(
            summary["uniqueness_rate"]
        )
        logs[f"{per_field_prefix['field_entropy']}{field}"] = float(
            summary["entropy_nats"]
        )
        distance = (
            summary.get("categorical_distribution", {}).get("total_variation")
            if summary.get("type") == "categorical"
            else (
                summary.get("numeric_distribution", {})
                .get("exact_value_distance", {})
                .get("total_variation")
                if summary.get("type") == "numeric"
                else summary.get("string_distribution", {})
                .get("shape_distance", {})
                .get("total_variation")
            )
        )
        if distance is not None:
            logs[f"{per_field_prefix['field_distance']}{field}"] = float(distance)
        rate = formats.get(f"format/{field}/template_rate")
        if rate is not None:
            logs[f"{per_field_prefix['field_format']}{field}"] = float(rate)
        reference_rate = reference_formats.get(f"format/{field}/template_rate")
        if reference_rate is not None:
            logs[f"{per_field_prefix['field_format_reference']}{field}"] = float(
                reference_rate
            )
    reference_presence = schema.get("reference_key_presence_rates") or {}
    for field, rate in sorted(reference_presence.items()):
        logs[f"{per_field_prefix['field_presence_reference']}{field}"] = float(rate)
    return logs


def log_validation_metrics(
    *,
    trainer,
    values: Mapping[str, float],
    step: int,
) -> bool:
    """Send rank-zero validation scalars to W&B without a Trainer log event.

    ``Trainer.log`` would route these through the console callback and print
    the wall of numbers these metrics are meant to leave, so they go straight
    to the run instead, on the ``train/global_step`` axis the Trainer's own
    logs already use. Returns whether the run accepted them.
    """
    if not _reporting_is_enabled(trainer, "wandb"):
        return False
    import wandb

    if wandb.run is None:
        return False
    wandb.run.log({**values, "train/global_step": int(step)})
    return True
