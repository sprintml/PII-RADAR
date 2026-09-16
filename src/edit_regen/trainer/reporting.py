"""Task-specific training reporting strategies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import torch
from torch import Tensor

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
)

_VAE_ACTIVE_VARIANCE_THRESHOLD = 0.01
_VAE_ACTIVE_KL_THRESHOLD = 0.01


@dataclass(frozen=True)
class ReGenReportBatch:
    """Model inputs and outputs needed by the ReGen reporting strategy.

    ``kl_beta`` is the coefficient the trainer applied this step, present only
    when the model trains its own posterior and its outputs carry ``kl_loss``.
    """

    model_inputs: Mapping[str, Any]
    outputs: object
    copy_token_id: int | None
    token_loss: Tensor | None = None
    kl_beta: float | None = None


@dataclass(frozen=True)
class ProfileReportBatch:
    """Dense outputs, targets, and structural profile annotations."""

    outputs: object
    labels: Tensor
    profile_token_roles: Tensor
    profile_field_ids: Tensor
    attention_mask: Tensor | None = None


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


class DDIMReportingStrategy:
    """Reduce posterior-DDIM diagnostics over each Trainer logging window."""

    def __init__(self) -> None:
        self._scalar_stats = _DistributedTensorAccumulator()
        self._coordinate_stats = _DistributedTensorAccumulator()
        self._timestep_extrema = _DistributedExtremaAccumulator()

    def should_capture(self, *, trainer, model) -> bool:
        del trainer
        return bool(model.training)

    def capture(self, *, trainer, model, outputs: object) -> None:
        del trainer, model
        per_loss = _output_value(outputs, "per_example_loss").detach().float()
        timesteps = _output_value(outputs, "timesteps").detach().float()
        snr = _output_value(outputs, "snr").detach().float()
        target = _output_value(outputs, "target_velocity").detach().float()
        predicted = _output_value(outputs, "predicted_velocity").detach().float()
        noisy = _output_value(outputs, "noisy_latent").detach().float()
        posterior = _output_value(outputs, "posterior_mean").detach().float()
        if per_loss.ndim != 1 or timesteps.shape != per_loss.shape:
            raise ValueError("DDIM per-example reporting tensors are misaligned")
        if any(value.shape != target.shape for value in (predicted, noisy, posterior)):
            raise ValueError("DDIM latent reporting tensors must align")
        if not all(
            torch.isfinite(value).all()
            for value in (per_loss, timesteps, snr, target, predicted, noisy, posterior)
        ):
            raise FloatingPointError("DDIM reporting received non-finite values")
        count = per_loss.numel()
        coordinate_count = posterior.numel()
        flat_posterior = posterior.flatten(start_dim=1)
        low = snr < 0.1
        middle = (snr >= 0.1) & (snr < 10.0)
        high = snr >= 10.0
        stats = torch.stack(
            (
                per_loss.sum(),
                per_loss.new_tensor(count),
                timesteps.sum(),
                target.square().sum(),
                predicted.square().sum(),
                noisy.square().sum(),
                posterior.sum(),
                posterior.square().sum(),
                flat_posterior.norm(dim=1).sum(),
                per_loss.new_tensor(coordinate_count),
                (per_loss * low).sum(),
                low.sum().to(per_loss.dtype),
                (per_loss * middle).sum(),
                middle.sum().to(per_loss.dtype),
                (per_loss * high).sum(),
                high.sum().to(per_loss.dtype),
            )
        )
        self._scalar_stats.add(stats)
        self._coordinate_stats.add(
            torch.stack(
                (
                    flat_posterior.sum(dim=0),
                    flat_posterior.square().sum(dim=0),
                    posterior.new_full(
                        (flat_posterior.shape[1],), posterior.shape[0]
                    ),
                )
            )
        )
        self._timestep_extrema.add(
            minima=timesteps.min().reshape(1),
            maxima=timesteps.max().reshape(1),
        )

    def flush(self, *, trainer, logs: dict[str, float]) -> None:
        stats = self._scalar_stats.reduce_and_reset(trainer)
        coordinates = self._coordinate_stats.reduce_and_reset(trainer)
        extrema = self._timestep_extrema.reduce_and_reset(trainer)
        if stats is None or coordinates is None or extrema is None:
            return
        count = stats[1].clamp_min(1.0)
        coordinate_count = stats[9].clamp_min(1.0)
        posterior_mean = stats[6] / coordinate_count
        posterior_variance = (stats[7] / coordinate_count) - posterior_mean.square()
        coordinate_means = coordinates[0] / coordinates[2].clamp_min(1.0)
        coordinate_variances = (
            coordinates[1] / coordinates[2].clamp_min(1.0)
            - coordinate_means.square()
        ).clamp_min(0.0)
        values = {
            "ddim/diffusion_loss": stats[0] / count,
            "ddim/timestep_mean": stats[2] / count,
            "ddim/timestep_min": extrema[0][0],
            "ddim/timestep_max": extrema[1][0],
            "ddim/target_velocity_rms": (stats[3] / coordinate_count).sqrt(),
            "ddim/predicted_velocity_rms": (stats[4] / coordinate_count).sqrt(),
            "ddim/noisy_latent_rms": (stats[5] / coordinate_count).sqrt(),
            "ddim/posterior_mean": posterior_mean,
            "ddim/posterior_std": posterior_variance.clamp_min(0.0).sqrt(),
            "ddim/posterior_l2_norm": stats[8] / count,
            "ddim/active_coordinate_count": coordinate_variances.gt(1.0e-4).sum(),
        }
        for name, loss_index, count_index in (
            ("low", 10, 11),
            ("mid", 12, 13),
            ("high", 14, 15),
        ):
            if float(stats[count_index]) > 0:
                values[f"ddim/snr_{name}_loss"] = (
                    stats[loss_index] / stats[count_index]
                )
        logs.update({name: float(value) for name, value in values.items()})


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


def _output_scalar(outputs: object, name: str) -> Tensor:
    """Read one scalar tensor; callers validate values together on the device."""
    value = _output_value(outputs, name)
    if not isinstance(value, Tensor) or value.numel() != 1:
        raise ValueError(f"Model output {name!r} must be a scalar tensor")
    return value.reshape(())


def _validate_reporting_values(
    checks: Sequence[tuple[Tensor, type[Exception], str]],
) -> None:
    """Preserve immediate validation errors with a single device-to-host read.

    Converting each CUDA predicate to bool separately serializes the reporting
    kernels with the host, even when every predicate succeeds. Queue all checks
    first and transfer their small result vector once instead.
    """
    if not checks:
        return
    device = checks[0][0].device
    valid = torch.stack(
        [condition.detach().to(device=device) for condition, _, _ in checks]
    ).cpu().tolist()
    for passed, (_, error_type, message) in zip(valid, checks, strict=True):
        if not passed:
            raise error_type(message)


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


def _next_step_is_due(
    trainer,
    steps: int | None,
    *,
    include_first_step: bool = False,
) -> bool:
    """Return whether the current microbatch feeds a due optimizer step."""
    if steps is None or steps <= 0:
        return False
    next_step = trainer.state.global_step + 1
    return next_step % steps == 0 or (include_first_step and next_step == 1)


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


class _DistributedExtremaAccumulator:
    """Accumulate fixed-shape minima/maxima and reduce them across ranks."""

    def __init__(self) -> None:
        self._minimum: Tensor | None = None
        self._maximum: Tensor | None = None

    def add(self, *, minima: Tensor, maxima: Tensor) -> None:
        minima = minima.detach()
        maxima = maxima.detach()
        if minima.shape != maxima.shape:
            raise ValueError("Extrema minima and maxima must have matching shapes")
        _validate_reporting_values((
            (torch.isfinite(minima).all() & torch.isfinite(maxima).all(),
             FloatingPointError, "Reporting extrema must be finite"),
            ((minima <= maxima).all(), ValueError,
             "Reporting minima cannot exceed maxima"),
        ))
        if self._minimum is None:
            self._minimum = minima.clone()
            self._maximum = maxima.clone()
            return
        if self._minimum.shape != minima.shape:
            raise ValueError("Reporting extrema changed shape between batches")
        self._minimum = torch.minimum(self._minimum, minima)
        self._maximum = torch.maximum(self._maximum, maxima)

    def reduce_and_reset(self, trainer) -> tuple[Tensor, Tensor] | None:
        minimum = self._minimum
        maximum = self._maximum
        if minimum is None or maximum is None:
            return None
        # Accelerate supports distributed MAX but not MIN.  Reducing the
        # negated minimum produces the global minimum without backend-specific
        # collectives.
        packed = torch.stack((maximum, -minimum))
        reduced = trainer.accelerator.reduce(packed, reduction="max")
        self._minimum = None
        self._maximum = None
        return -reduced[1], reduced[0]


def _terminator_buckets(
    eos_token_id: int | None,
    pad_token_id: int | None,
) -> tuple[tuple[str, int], ...]:
    """Name the target-token buckets reported apart from profile content."""
    if eos_token_id is not None and eos_token_id == pad_token_id:
        # A tokenizer that maps PAD onto EOS cannot separate the two suffixes,
        # so the canvas terminator becomes a single reported bucket.
        return (("eos_pad_tokens", int(eos_token_id)),)
    buckets = []
    if eos_token_id is not None:
        buckets.append(("eos_tokens", int(eos_token_id)))
    if pad_token_id is not None:
        buckets.append(("pad_tokens", int(pad_token_id)))
    return tuple(buckets)


def _pack_left(
    values: Tensor,
    valid_mask: Tensor,
    max_length: int,
    fill_value: int,
) -> Tensor:
    """Compact mask-valid entries into a right-padded fixed-width tensor."""
    if values.shape != valid_mask.shape:
        raise ValueError("Packed values and their valid mask must align")
    packed = values.new_full((values.shape[0], max_length), fill_value)
    if max_length == 0:
        return packed
    if int(valid_mask.sum(dim=1).max().item()) > max_length:
        raise ValueError("Packed width cannot hold every valid entry")
    positions = valid_mask.cumsum(dim=1) - 1
    rows = torch.arange(values.shape[0], device=values.device).unsqueeze(1)
    rows = rows.expand_as(values)
    packed[rows[valid_mask], positions[valid_mask]] = values[valid_mask]
    return packed


class _ReconstructionSplitReporter:
    """Split reconstruction NLL across profile, EOS, and PAD target tokens."""

    def __init__(
        self,
        *,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
    ) -> None:
        self._totals = _DistributedTensorAccumulator()
        self.buckets = _terminator_buckets(eos_token_id, pad_token_id)

    @property
    def enabled(self) -> bool:
        return bool(self.buckets)

    def capture(
        self,
        *,
        outputs: object,
        labels: Tensor,
        attention_valid: Tensor,
    ) -> None:
        """Accumulate one microbatch of per-bucket NLL sums and counts."""
        if not self.enabled:
            return
        token_nll = _output_value(outputs, "reconstruction_token_nll")
        if (
            not isinstance(token_nll, Tensor)
            or token_nll.ndim != 2
            or token_nll.shape[0] != labels.shape[0]
        ):
            raise ValueError(
                "Profile outputs must expose per-token reconstruction NLL with "
                "shape [batch, packed_sequence]"
            )
        token_nll = token_nll.detach().to(dtype=torch.float64)
        if not torch.isfinite(token_nll).all():
            raise FloatingPointError(
                "Profile per-token reconstruction NLL is non-finite"
            )
        # The decoder scores the attention-valid positions compacted to the
        # left, so the labels are packed the same way before being split.
        packed_labels = _pack_left(
            labels.to(device=token_nll.device),
            attention_valid.to(device=token_nll.device),
            int(token_nll.shape[1]),
            -100,
        )
        supervised = packed_labels.ne(-100)
        bucket_masks = [
            supervised & packed_labels.eq(token_id) for _, token_id in self.buckets
        ]
        content = supervised.clone()
        for mask in bucket_masks:
            content &= ~mask
        totals = []
        for mask in (content, *bucket_masks):
            weights = mask.to(dtype=token_nll.dtype)
            totals.append((token_nll * weights).sum())
            totals.append(weights.sum())
        self._totals.add(torch.stack(totals))

    def flush(
        self,
        *,
        trainer,
        logs: dict[str, float],
        profile_divisor: float,
        prefix: str,
    ) -> None:
        """Reduce one window of per-bucket totals into log scalars."""
        totals = self._totals.reduce_and_reset(trainer)
        if totals is None:
            if self.enabled:
                raise RuntimeError("Reconstruction split accumulator is out of sync")
            return
        if totals.shape != (2 * (len(self.buckets) + 1),):
            raise ValueError("Reduced reconstruction split has an invalid shape")
        if profile_divisor <= 0.0:
            raise ValueError("Reconstruction split requires a positive divisor")
        values = [float(value) for value in totals.tolist()]
        names = ("profile_tokens", *(name for name, _ in self.buckets))
        token_total = sum(values[1::2])
        for index, name in enumerate(names):
            nll_sum = values[2 * index]
            token_count = values[2 * index + 1]
            logs[f"{prefix}reconstruction_nll/{name}"] = nll_sum / profile_divisor
            if token_count > 0.0:
                logs[f"{prefix}reconstruction_nll_per_token/{name}"] = (
                    nll_sum / token_count
                )
            if token_total > 0.0:
                logs[f"{prefix}target_token_fraction/{name}"] = (
                    token_count / token_total
                )


class ReGenReportingStrategy:
    """Report component losses and gate rates for the ReGen objective.

    There is no story-aligned vocabulary distribution to decode prediction
    tables from: replacements are CTC-decoded from a span's expanded frames.
    The gate confusion is counted in the model's forward instead, at the fixed
    0.5 threshold the checkpoint-selection metrics use.
    """

    def __init__(self) -> None:
        self._component_stats = _DistributedTensorAccumulator()
        self._gate_counts = _DistributedTensorAccumulator()
        # Set on the first capture: a run either trains a posterior or not,
        # and the KL terms are logged only for one that does.
        self._variational: bool | None = None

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
        kl_loss = (
            outputs.get("kl_loss")
            if isinstance(outputs, Mapping)
            else getattr(outputs, "kl_loss", None)
        )
        variational = kl_loss is not None
        if self._variational is None:
            self._variational = variational
        elif self._variational != variational:
            raise ValueError("ReGen outputs changed between variational and not")
        if variational and batch.kl_beta is None:
            raise ValueError("A KL loss needs the beta the trainer applied to it")
        component_losses = torch.stack(
            (
                _output_value(outputs, "copy_loss").detach().mean(),
                _output_value(outputs, "edit_loss").detach().mean(),
                token_loss.detach().mean(),
                kl_loss.detach().mean() if variational else token_loss.new_zeros(()),
                _output_value(outputs, "posterior_std").detach().mean()
                if variational
                else token_loss.new_zeros(()),
                token_loss.new_tensor(batch.kl_beta if variational else 0.0),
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
        component_means = component_stats[:6] / component_stats[6]
        logs.update({
            "copy_loss": component_means[0].item(),
            "edit_loss": component_means[1].item(),
            "ctc_loss": component_means[2].item(),
        })
        if self._variational:
            logs.update({
                "kl_loss": component_means[3].item(),
                "posterior_std": component_means[4].item(),
                "kl_beta": component_means[5].item(),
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

_GATE_RATE_KEYS = ("precision", "recall", "f1", "fpr")
_GATE_COUNT_KEYS = (
    "true_positives",
    "false_positives",
    "false_negatives",
    "true_negatives",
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
    best = max(rows, key=lambda row: row["f1"])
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
    return logs


VALIDATION_WARMUP_PREFIX = "eval"
# One section per per-field family, named `eval_<metric>/<field>`.
VALIDATION_WARMUP_FIELD_METRICS = (
    "field_acc",
    "field_acc_changed",
    "length",
    "formatting",
    "formatting_reference",
)


def warmup_validation_logs(result: Mapping[str, Any]) -> dict[str, float]:
    """Flatten one replacement-warmup validation into the ``eval*`` groups.

    The gate is frozen in that stage, so the run is judged on the gold-span
    diagnostic alone, broken down by profile field: ``field_acc`` is exact
    text match over every span and ``field_acc_changed`` over the spans whose
    target differs from the source (a same-value span is a copy-through target,
    and ``sex`` or ``region`` agree between two random profiles often);
    ``length`` is the share of spans decoded to the target's token count;
    ``formatting`` is mined-template validity of the predicted identifier
    values, next to ``formatting_reference``, the same check on the gold values,
    which is the inventory's coverage ceiling rather than a constant one.

    The aggregates land in ``eval/``; each per-field family is its own W&B
    section, ``eval_field_acc/<field>``, ``eval_length/<field>`` and so on.
    """
    prefix = f"{VALIDATION_WARMUP_PREFIX}/"
    per_field_prefix = {
        name: f"{VALIDATION_WARMUP_PREFIX}_{name}/"
        for name in VALIDATION_WARMUP_FIELD_METRICS
    }
    diagnostic = result["ctc_diagnostic"]
    per_field = diagnostic["per_field"]
    totals: dict[str, float] = {}
    for tallies in per_field.values():
        for name, value in tallies.items():
            totals[name] = totals.get(name, 0.0) + float(value)

    def rate(numerator: float, denominator: float) -> float:
        return float(numerator) / max(float(denominator), 1.0)

    logs = {
        f"{prefix}ctc_loss": float(diagnostic["ctc_loss"]),
        f"{prefix}sample_count": float(result["sample_count"]),
        f"{prefix}elapsed_seconds": float(result["elapsed_seconds"]),
        f"{prefix}spans": float(totals.get("spans", 0.0)),
        f"{prefix}changed_spans": float(totals.get("changed_spans", 0.0)),
        f"{prefix}field_acc": rate(totals.get("exact", 0.0), totals.get("spans", 0.0)),
        f"{prefix}field_acc_changed": rate(
            totals.get("exact_changed", 0.0), totals.get("changed_spans", 0.0)
        ),
        f"{prefix}length": rate(totals.get("length_match", 0.0), totals.get("spans", 0.0)),
        f"{prefix}length_ratio": rate(
            totals.get("output_tokens", 0.0), totals.get("target_tokens", 0.0)
        ),
        f"{prefix}empty_span_fraction": float(diagnostic["empty_span_fraction"]),
        f"{prefix}token_error_rate": float(diagnostic["token_error_rate"]),
    }
    if totals.get("format_spans"):
        logs[f"{prefix}formatting"] = rate(totals["format_valid"], totals["format_spans"])
        logs[f"{prefix}formatting_reference"] = rate(
            totals["format_reference"], totals["format_spans"]
        )
    for field, tally in sorted(per_field.items()):
        logs[f"{per_field_prefix['field_acc']}{field}"] = rate(tally["exact"], tally["spans"])
        logs[f"{per_field_prefix['length']}{field}"] = rate(
            tally["length_match"], tally["spans"]
        )
        if tally.get("changed_spans"):
            logs[f"{per_field_prefix['field_acc_changed']}{field}"] = rate(
                tally["exact_changed"], tally["changed_spans"]
            )
        if tally.get("format_spans"):
            logs[f"{per_field_prefix['formatting']}{field}"] = rate(
                tally["format_valid"], tally["format_spans"]
            )
            logs[f"{per_field_prefix['formatting_reference']}{field}"] = rate(
                tally["format_reference"], tally["format_spans"]
            )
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


class ProfileReportingStrategy:
    """Report overall, key, value, and exact-match metrics for profiles."""

    def __init__(
        self,
        *,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        field_names: Sequence[str] = PROFILE_KEYS,
    ) -> None:
        self._metric_counts = _DistributedTensorAccumulator()
        self._field_value_counts = _DistributedTensorAccumulator()
        self._reconstruction_split = _ReconstructionSplitReporter(
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        # The dataset's own field vocabulary, so per-field metrics carry the
        # names the cache was built with rather than a hardcoded corpus's.
        self._field_names = tuple(str(name) for name in field_names)
        if not self._field_names:
            raise ValueError("field_names must not be empty")

    def should_capture(self, *, trainer, model) -> bool:
        return (
            model.training
            and _next_step_is_due(
                trainer,
                getattr(trainer.state, "logging_steps", None),
                include_first_step=getattr(
                    trainer.args,
                    "logging_first_step",
                    False,
                ),
            )
        )

    def _profile_fields(self, *, trainer) -> tuple[str, ...] | None:
        """Return canonical field names when per-field W&B metrics are enabled."""
        if not _reporting_is_enabled(trainer, "wandb"):
            return None
        return self._field_names

    def _capture_field_value_counts(
        self,
        *,
        trainer,
        packed_field_ids: Tensor,
        value_mask: Tensor,
        correct_mask: Tensor,
    ) -> None:
        """Accumulate value-token correctness for each annotated field."""
        if not value_mask.any():
            return
        fields = self._profile_fields(trainer=trainer)
        if fields is None:
            return
        field_ids = torch.arange(
            len(fields),
            device=packed_field_ids.device,
        )
        field_masks = (
            value_mask.unsqueeze(0)
            & packed_field_ids.unsqueeze(0).eq(field_ids.view(-1, 1, 1))
        )
        field_counts = torch.stack(
            (
                (correct_mask.unsqueeze(0) & field_masks).sum(dim=(1, 2)),
                field_masks.sum(dim=(1, 2)),
            ),
            dim=1,
        )
        self._field_value_counts.add(field_counts)

    def capture(
        self,
        *,
        trainer,
        model,
        batch: ProfileReportBatch,
    ) -> None:
        """Accumulate packed token and whole-profile correctness counts."""
        if not self.should_capture(trainer=trainer, model=model):
            return

        loss = _output_value(batch.outputs, "loss")
        if not isinstance(loss, Tensor) or loss.numel() == 0:
            raise ValueError(
                "Profile model outputs must contain a non-empty loss tensor"
            )
        logits = _output_value(batch.outputs, "logits")
        labels = batch.labels
        attention_mask = batch.attention_mask
        token_roles = batch.profile_token_roles
        field_ids = batch.profile_field_ids
        if not isinstance(logits, Tensor) or logits.ndim != 3:
            raise ValueError(
                "Profile model outputs must contain dense logits with shape "
                "[batch, profile_slots + max_valid_sequence, vocabulary]"
            )
        if not isinstance(labels, Tensor) or labels.ndim != 2:
            raise ValueError(
                "Profile labels must be a tensor with shape [batch, sequence]"
            )
        if logits.shape[0] != labels.shape[0]:
            raise ValueError(
                "Profile logits and labels must have the same batch size; "
                f"got {logits.shape[0]} and {labels.shape[0]}"
            )
        if logits.shape[2] <= 0:
            raise ValueError("Profile logits vocabulary dimension must be positive")
        for annotation, name in (
            (token_roles, "profile_token_roles"),
            (field_ids, "profile_field_ids"),
        ):
            if not isinstance(annotation, Tensor) or annotation.shape != labels.shape:
                raise ValueError(f"{name} must match the profile labels shape")
        valid_roles = (
            token_roles.eq(PROFILE_TOKEN_ROLE_OTHER)
            | token_roles.eq(PROFILE_TOKEN_ROLE_KEY)
            | token_roles.eq(PROFILE_TOKEN_ROLE_VALUE)
        )
        if not valid_roles.all():
            raise ValueError("profile_token_roles contains an unknown role")
        if not (
            field_ids.ge(PROFILE_NO_FIELD_ID)
            & field_ids.lt(len(self._field_names))
        ).all():
            raise ValueError("profile_field_ids contains an unknown field ID")
        structural = token_roles.ne(PROFILE_TOKEN_ROLE_OTHER)
        if not field_ids[structural].ge(0).all() or not field_ids[~structural].eq(
            PROFILE_NO_FIELD_ID
        ).all():
            raise ValueError("profile roles and field IDs are inconsistent")

        if attention_mask is None:
            attention_valid = torch.ones_like(labels, dtype=torch.bool)
        else:
            if not isinstance(attention_mask, Tensor) or attention_mask.ndim != 2:
                raise ValueError(
                    "Profile attention_mask must be a tensor with shape "
                    "[batch, sequence]"
                )
            if attention_mask.shape != labels.shape:
                raise ValueError(
                    "Profile attention_mask must match labels shape; "
                    f"got {tuple(attention_mask.shape)} and {tuple(labels.shape)}"
                )
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError(
                    "Profile attention_mask values must be 0/False or 1/True"
                )
            attention_valid = attention_mask.to(
                device=labels.device,
                dtype=torch.bool,
            )

        valid_lengths = attention_valid.sum(dim=1)
        max_valid_length = (
            int(valid_lengths.max().item()) if valid_lengths.numel() else 0
        )
        prefix_length = int(logits.shape[1]) - max_valid_length
        if prefix_length <= 0:
            raise ValueError(
                "Profile logits must contain at least one profile-prefix position "
                "in addition to the target canvas"
            )

        packed_labels = labels.new_full(
            (labels.shape[0], max_valid_length),
            -100,
        )
        packed_roles = token_roles.new_full(
            (labels.shape[0], max_valid_length),
            PROFILE_TOKEN_ROLE_OTHER,
        )
        packed_field_ids = field_ids.new_full(
            (labels.shape[0], max_valid_length),
            PROFILE_NO_FIELD_ID,
        )
        if max_valid_length:
            compact_positions = attention_valid.cumsum(dim=1) - 1
            batch_positions = torch.arange(
                labels.shape[0],
                device=labels.device,
            ).unsqueeze(1)
            batch_positions = batch_positions.expand_as(labels)
            packed_labels[
                batch_positions[attention_valid],
                compact_positions[attention_valid],
            ] = labels[attention_valid]
            packed_roles[
                batch_positions[attention_valid],
                compact_positions[attention_valid],
            ] = token_roles[attention_valid]
            packed_field_ids[
                batch_positions[attention_valid],
                compact_positions[attention_valid],
            ] = field_ids[attention_valid]

        start = prefix_length - 1
        predicted_ids = logits[
            :, start : start + max_valid_length
        ].detach().argmax(dim=-1)
        packed_labels = packed_labels.to(device=predicted_ids.device)
        valid_mask = packed_labels.ne(-100)
        correct_mask = predicted_ids.eq(packed_labels)

        packed_roles = packed_roles.to(device=predicted_ids.device)
        packed_field_ids = packed_field_ids.to(device=predicted_ids.device)
        key_mask = valid_mask & packed_roles.eq(PROFILE_TOKEN_ROLE_KEY)
        value_mask = valid_mask & packed_roles.eq(PROFILE_TOKEN_ROLE_VALUE)
        self._capture_field_value_counts(
            trainer=trainer,
            packed_field_ids=packed_field_ids,
            value_mask=value_mask,
            correct_mask=correct_mask,
        )

        self._reconstruction_split.capture(
            outputs=batch.outputs,
            labels=labels,
            attention_valid=attention_valid,
        )

        valid_profiles = valid_mask.any(dim=1)
        exact_profiles = (correct_mask | ~valid_mask).all(dim=1) & valid_profiles
        self._metric_counts.add(
            torch.stack(
                (
                    (correct_mask & valid_mask).sum(),
                    valid_mask.sum(),
                    (correct_mask & key_mask).sum(),
                    key_mask.sum(),
                    (correct_mask & value_mask).sum(),
                    value_mask.sum(),
                    exact_profiles.sum(),
                    valid_profiles.sum(),
                )
            )
        )

    def flush(self, *, trainer, logs: dict[str, float]) -> None:
        """Reduce pending profile counts into one training log event."""
        if "loss" not in logs:
            return
        metric_counts = self._metric_counts.reduce_and_reset(trainer)
        if metric_counts is None:
            return
        field_value_counts = self._field_value_counts.reduce_and_reset(trainer)

        (
            correct_tokens,
            token_count,
            correct_key_tokens,
            key_token_count,
            correct_value_tokens,
            value_token_count,
            exact_profiles,
            profile_count,
        ) = metric_counts.tolist()
        if token_count > 0:
            logs["profile_token_accuracy"] = correct_tokens / token_count
        if key_token_count > 0:
            logs["profile_key_token_accuracy"] = (
                correct_key_tokens / key_token_count
            )
        if value_token_count > 0:
            logs["profile_value_token_accuracy"] = (
                correct_value_tokens / value_token_count
            )
        if field_value_counts is not None:
            if (
                field_value_counts.shape != (len(self._field_names), 2)
            ):
                raise ValueError("Profile field value counts have an invalid shape")
            for field_name, (correct_field_tokens, field_token_count) in zip(
                self._field_names,
                field_value_counts.tolist(),
                strict=True,
            ):
                if field_token_count > 0:
                    logs[f"profile_value_token_accuracy/{field_name}"] = (
                        correct_field_tokens / field_token_count
                    )
        if profile_count > 0:
            logs["profile_exact_match"] = exact_profiles / profile_count
            self._reconstruction_split.flush(
                trainer=trainer,
                logs=logs,
                profile_divisor=float(profile_count),
                prefix="profile_",
            )


class VAEProfileReportingStrategy:
    """Report reconstruction quality, ELBO terms, and posterior health."""

    def __init__(
        self,
        *,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        field_names: Sequence[str] = PROFILE_KEYS,
    ) -> None:
        self._profile_metrics = ProfileReportingStrategy(field_names=field_names)
        self._scalar_totals = _DistributedTensorAccumulator()
        self._posterior_totals = _DistributedTensorAccumulator()
        self._posterior_extrema = _DistributedExtremaAccumulator()
        # The canvas closes each profile with EOS and then holds PAD, so those
        # suffixes are reported apart from the profile content tokens.
        self._reconstruction_split = _ReconstructionSplitReporter(
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        self._latent_dim: int | None = None
        self._latent_slots: int | None = None

    def should_capture(self, *, trainer, model) -> bool:
        """Capture every training microbatch and never capture evaluation."""
        del trainer
        return bool(model.training)

    @staticmethod
    def _attention_valid(batch: ProfileReportBatch) -> Tensor:
        """Return the decoder-visible positions of one reporting batch."""
        labels = batch.labels
        attention_mask = batch.attention_mask
        if attention_mask is None:
            return torch.ones_like(labels, dtype=torch.bool)
        if (
            not isinstance(attention_mask, Tensor)
            or attention_mask.shape != labels.shape
        ):
            raise ValueError(
                "VAE profile attention_mask must match the labels shape"
            )
        return attention_mask.to(device=labels.device, dtype=torch.bool)

    def _posterior_parameters(
        self,
        *,
        outputs: object,
        batch_size: int,
    ) -> tuple[Tensor, Tensor]:
        mean = _output_value(outputs, "posterior_mean")
        log_variance = _output_value(outputs, "posterior_log_variance")
        if (
            not isinstance(mean, Tensor)
            or not isinstance(log_variance, Tensor)
            or mean.ndim != 3
            or mean.shape != log_variance.shape
        ):
            raise ValueError(
                "VAE posterior mean and log variance must be matching "
                "[batch, slots, latent] tensors"
            )
        if mean.shape[0] != batch_size or mean.shape[1] <= 0 or mean.shape[2] <= 0:
            raise ValueError(
                "VAE posterior tensors must match the profile batch and have "
                "a positive latent width"
            )
        latent_slots = int(mean.shape[1])
        latent_dim = int(mean.shape[2])
        if self._latent_slots is None:
            self._latent_slots = latent_slots
        elif self._latent_slots != latent_slots:
            raise ValueError("VAE posterior slot count changed between batches")
        if self._latent_dim is None:
            self._latent_dim = latent_dim
        elif self._latent_dim != latent_dim:
            raise ValueError("VAE posterior latent width changed between batches")
        return mean, log_variance

    def capture(
        self,
        *,
        trainer,
        model,
        batch: ProfileReportBatch,
    ) -> None:
        """Accumulate one training microbatch of VAE sufficient statistics."""
        if not self.should_capture(trainer=trainer, model=model):
            return

        labels = batch.labels
        if not isinstance(labels, Tensor) or labels.ndim != 2:
            raise ValueError(
                "VAE profile labels must be a tensor with shape [batch, sequence]"
            )
        batch_size = int(labels.shape[0])
        if batch_size <= 0:
            raise ValueError("VAE reporting batches must be non-empty")
        attention_valid = self._attention_valid(batch)
        supervised_token_count = (labels.ne(-100) & attention_valid).sum()
        mean, log_variance = self._posterior_parameters(
            outputs=batch.outputs,
            batch_size=batch_size,
        )

        scalar_names = (
            "loss", "reconstruction_loss", "kl_loss", "negative_elbo", "kl_beta",
        )
        scalars = tuple(_output_scalar(batch.outputs, name) for name in scalar_names)
        objective, reconstruction, kl, negative_elbo, beta = scalars

        with torch.no_grad(), torch.autocast(
            device_type=mean.device.type,
            enabled=False,
        ):
            mean_fp64 = mean.detach().to(dtype=torch.float64)
            log_variance_fp64 = log_variance.detach().to(dtype=torch.float64)
            flat_mean = mean_fp64.flatten(start_dim=1)
            coordinate_kl = 0.5 * (
                mean_fp64.square()
                + log_variance_fp64.exp()
                - 1.0
                - log_variance_fp64
            )
            coordinate_kl.clamp_min_(0.0)
            sigma = torch.exp(0.5 * log_variance_fp64)

            checks = []
            if batch.attention_mask is not None:
                checks.append((
                    ((batch.attention_mask == 0) | (batch.attention_mask == 1)).all(),
                    ValueError,
                    "VAE profile attention_mask values must be 0/False or 1/True",
                ))
            checks.extend((
                (supervised_token_count > 0, ValueError,
                 "VAE reporting requires supervised profile tokens"),
                (torch.isfinite(mean.detach()).all(), FloatingPointError,
                 "VAE posterior mean is non-finite"),
                (torch.isfinite(log_variance.detach()).all(), FloatingPointError,
                 "VAE posterior log variance is non-finite"),
            ))
            checks.extend(
                (torch.isfinite(value.detach()), FloatingPointError,
                 f"Model output {name!r} is non-finite")
                for name, value in zip(scalar_names, scalars, strict=True)
            )
            checks.extend((
                (beta.detach() >= 0.0, ValueError, "VAE KL beta must be non-negative"),
                (torch.isfinite(coordinate_kl).all(), FloatingPointError,
                 "VAE coordinate KL is non-finite"),
                (torch.isfinite(sigma).all(), FloatingPointError,
                 "VAE posterior standard deviation is non-finite"),
            ))
            _validate_reporting_values(checks)

            profile_count = mean_fp64.new_tensor(float(batch_size))
            token_count = supervised_token_count.to(
                device=mean.device,
                dtype=torch.float64,
            )
            scalar_totals = torch.stack(
                (
                    objective.detach().to(dtype=torch.float64) * profile_count,
                    reconstruction.detach().to(dtype=torch.float64)
                    * profile_count,
                    kl.detach().to(dtype=torch.float64) * profile_count,
                    negative_elbo.detach().to(dtype=torch.float64)
                    * profile_count,
                    beta.detach().to(dtype=torch.float64) * profile_count,
                    beta.detach().to(dtype=torch.float64)
                    * kl.detach().to(dtype=torch.float64)
                    * profile_count,
                    sigma.sum(),
                    flat_mean.norm(dim=1).sum(),
                    profile_count,
                    token_count,
                )
            )
            posterior_totals = torch.stack(
                (
                    flat_mean.sum(dim=0),
                    flat_mean.square().sum(dim=0),
                    coordinate_kl.flatten(start_dim=1).sum(dim=0),
                )
            )
            kl_per_profile = coordinate_kl.sum(dim=(1, 2))
            extrema_minima = torch.stack(
                (kl_per_profile.min(), sigma.min())
            )
            extrema_maxima = torch.stack(
                (kl_per_profile.max(), sigma.max())
            )

        self._scalar_totals.add(scalar_totals)
        self._posterior_totals.add(posterior_totals)
        self._reconstruction_split.capture(
            outputs=batch.outputs,
            labels=labels,
            attention_valid=attention_valid,
        )
        self._posterior_extrema.add(
            minima=extrema_minima,
            maxima=extrema_maxima,
        )
        # Profile reconstruction accuracy remains sampled only on the logging
        # step selected by ProfileReportingStrategy.
        self._profile_metrics.capture(
            trainer=trainer,
            model=model,
            batch=batch,
        )

    def flush(self, *, trainer, logs: dict[str, float]) -> None:
        """Reduce one training window into tracker-compatible scalar metrics."""
        self._profile_metrics.flush(trainer=trainer, logs=logs)
        if "loss" not in logs:
            return

        scalar_totals = self._scalar_totals.reduce_and_reset(trainer)
        if scalar_totals is None:
            return
        posterior_totals = self._posterior_totals.reduce_and_reset(trainer)
        extrema = self._posterior_extrema.reduce_and_reset(trainer)
        if posterior_totals is None or extrema is None:
            raise RuntimeError("VAE reporting accumulators are out of sync")
        if scalar_totals.shape != (10,):
            raise ValueError("Reduced VAE scalar totals have an invalid shape")
        if posterior_totals.ndim != 2 or posterior_totals.shape[0] != 3:
            raise ValueError("Reduced VAE posterior totals have an invalid shape")

        (
            objective_sum,
            reconstruction_sum,
            kl_sum,
            negative_elbo_sum,
            beta_sum,
            weighted_kl_sum,
            sigma_sum,
            posterior_mean_l2_sum,
            profile_count,
            supervised_token_count,
        ) = scalar_totals
        profile_count_value = float(profile_count.item())
        supervised_token_count_value = float(supervised_token_count.item())
        if profile_count_value <= 0.0:
            raise ValueError("Reduced VAE profile count must be positive")
        if supervised_token_count_value <= 0.0:
            raise ValueError("Reduced VAE supervised token count must be positive")

        latent_coordinates = int(posterior_totals.shape[1])
        if (
            latent_coordinates <= 0
            or self._latent_dim is None
            or self._latent_slots is None
        ):
            raise ValueError("Reduced VAE posterior topology is invalid")
        if latent_coordinates != self._latent_dim * self._latent_slots:
            raise ValueError("Reduced VAE posterior coordinate count is invalid")
        mean_sum, mean_square_sum, coordinate_kl_sum = posterior_totals
        coordinate_mean = mean_sum / profile_count
        coordinate_variance = (
            mean_square_sum / profile_count - coordinate_mean.square()
        ).clamp_min(0.0)
        coordinate_kl_mean = coordinate_kl_sum / profile_count
        active_dimensions = coordinate_variance.gt(
            _VAE_ACTIVE_VARIANCE_THRESHOLD
        ).sum()
        kl_active_dimensions = coordinate_kl_mean.gt(
            _VAE_ACTIVE_KL_THRESHOLD
        ).sum()
        extrema_minima, extrema_maxima = extrema
        if extrema_minima.shape != (2,) or extrema_maxima.shape != (2,):
            raise ValueError("Reduced VAE posterior extrema have an invalid shape")

        profile_divisor = profile_count_value
        logs.update(
            {
                "vae_objective": float(objective_sum.item()) / profile_divisor,
                "vae_reconstruction_nll": float(reconstruction_sum.item())
                / profile_divisor,
                "vae_reconstruction_nll_per_token": float(
                    reconstruction_sum.item()
                )
                / supervised_token_count_value,
                "vae_kl": float(kl_sum.item()) / profile_divisor,
                "vae_kl_per_latent_dimension": float(kl_sum.item())
                / (profile_divisor * latent_coordinates),
                "vae_weighted_kl": float(weighted_kl_sum.item())
                / profile_divisor,
                "vae_negative_elbo": float(negative_elbo_sum.item())
                / profile_divisor,
                "vae_beta": float(beta_sum.item()) / profile_divisor,
                "vae_kl_per_profile_min": float(extrema_minima[0].item()),
                "vae_kl_per_profile_max": float(extrema_maxima[0].item()),
                "vae_posterior_std": float(sigma_sum.item())
                / (profile_divisor * latent_coordinates),
                "vae_posterior_std_min": float(extrema_minima[1].item()),
                "vae_posterior_std_max": float(extrema_maxima[1].item()),
                "vae_posterior_mean_l2": float(posterior_mean_l2_sum.item())
                / profile_divisor,
                "vae_active_dimensions": float(active_dimensions.item()),
                "vae_active_fraction": float(active_dimensions.item())
                / latent_coordinates,
                "vae_kl_active_dimensions": float(
                    kl_active_dimensions.item()
                ),
                "vae_kl_active_fraction": float(kl_active_dimensions.item())
                / latent_coordinates,
                "vae_latent_slots": float(self._latent_slots),
                "vae_latent_width": float(self._latent_dim),
                "vae_latent_coordinates": float(latent_coordinates),
            }
        )
        self._reconstruction_split.flush(
            trainer=trainer,
            logs=logs,
            profile_divisor=profile_divisor,
            prefix="vae_",
        )
