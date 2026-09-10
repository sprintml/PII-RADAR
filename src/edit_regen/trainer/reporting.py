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
from src.edit_regen.models.losses import label_masks

_WANDB_PREDICTION_COLUMNS = (
    "step",
    "epoch",
    "batch_row",
    "input_text",
    "target_text",
    "prediction_text",
)

_WANDB_EDIT_COLUMNS = (
    "step",
    "epoch",
    "batch_row",
    "edit_idx",
    "correct",
    "input_edit",
    "target_edit",
    "predicted_edit",
)

_VAE_ACTIVE_VARIANCE_THRESHOLD = 0.01
_VAE_ACTIVE_KL_THRESHOLD = 0.01


@dataclass(frozen=True)
class ReGenReportBatch:
    """Model inputs and outputs needed by the ReGen reporting strategy."""

    model_inputs: Mapping[str, Any]
    outputs: object
    copy_token_id: int | None
    token_loss: Tensor | None = None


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


def _decode(
    tokenizer,
    token_ids: Tensor,
    *,
    skip_special_tokens: bool = True,
) -> str:
    """Decode one token sequence without tokenizer cleanup."""
    return tokenizer.decode(
        token_ids.detach().cpu().tolist(),
        skip_special_tokens=skip_special_tokens,
        clean_up_tokenization_spaces=False,
    )


def _edit_spans(edit_mask: Tensor) -> list[slice]:
    """Return contiguous slices covering all true positions in a 1-D mask."""
    positions = edit_mask.nonzero(as_tuple=False).flatten().tolist()
    if not positions:
        return []

    spans = []
    start = previous = positions[0]
    for position in positions[1:]:
        if position != previous + 1:
            spans.append(slice(start, previous + 1))
            start = position
        previous = position
    spans.append(slice(start, previous + 1))
    return spans


def _decoded_prediction_row(
    tokenizer,
    input_ids: Tensor,
    labels: Tensor,
    valid_mask: Tensor,
    edit_mask: Tensor,
    token_logits: Tensor,
) -> dict[str, object]:
    """Decode full sequences and edit spans for one compact-logit row."""
    edit_count = int(edit_mask.sum().item())
    prediction_ids = token_logits[:edit_count].argmax(dim=-1).to(input_ids.device)

    target_ids = input_ids.clone()
    target_ids[edit_mask] = labels[edit_mask]
    reconstructed_prediction_ids = input_ids.clone()
    reconstructed_prediction_ids[edit_mask] = prediction_ids

    spans = _edit_spans(edit_mask)
    return {
        "input_text": _decode(tokenizer, input_ids[valid_mask]),
        "target_text": _decode(tokenizer, target_ids[valid_mask]),
        "prediction_text": _decode(tokenizer, reconstructed_prediction_ids[valid_mask]),
        "input_edits": [_decode(tokenizer, input_ids[span]) for span in spans],
        "target_edits": [_decode(tokenizer, target_ids[span]) for span in spans],
        "predicted_edits": [
            _decode(tokenizer, reconstructed_prediction_ids[span]) for span in spans
        ],
    }


class _WandbReGenPredictionTables:
    """Capture and append ReGen examples to incremental W&B tables."""

    def __init__(self) -> None:
        self._pending_row = None
        self._prediction_table = None
        self._edit_table = None

    def capture(
        self,
        *,
        trainer,
        model_inputs: Mapping[str, Any],
        sliced_labels: Tensor,
        sliced_attention_mask: Tensor | None,
        edit_mask: Tensor,
        slice_indices,
        token_logits: Tensor,
    ) -> None:
        """Retain the first editable rank-zero example at a due cadence."""
        if (
            self._pending_row is not None
            or not _reporting_is_enabled(trainer, "wandb")
            or not _next_step_is_due(
                trainer,
                getattr(trainer.args, "prediction_logging_steps", None),
                include_first_step=True,
            )
        ):
            return

        tokenizer = getattr(trainer, "processing_class", None)
        if tokenizer is None or not trainer.is_world_process_zero():
            return

        input_ids = model_inputs.get("input_ids")
        editable_rows = edit_mask.any(dim=1).nonzero(as_tuple=False).flatten()
        if input_ids is None or editable_rows.numel() == 0:
            return

        batch_row = int(editable_rows[0].item())
        sliced_input_ids = input_ids[:, slice_indices]
        valid_mask = sliced_labels.ne(-100)
        if sliced_attention_mask is not None:
            valid_mask &= sliced_attention_mask.to(dtype=bool)

        # Compact logits drop rows without edits, so the first editable batch row
        # always corresponds to compact row zero.
        row = _decoded_prediction_row(
            tokenizer=tokenizer,
            input_ids=sliced_input_ids[batch_row],
            labels=sliced_labels[batch_row],
            valid_mask=valid_mask[batch_row],
            edit_mask=edit_mask[batch_row],
            token_logits=token_logits.detach()[0],
        )
        row.update(
            {
                "step": trainer.state.global_step + 1,
                "epoch": trainer.state.epoch,
                "batch_row": batch_row,
            }
        )
        self._pending_row = row

    def flush(self, trainer) -> None:
        """Append the pending comparison to incremental W&B tables."""
        row = self._pending_row
        self._pending_row = None
        if (
            row is None
            or not _reporting_is_enabled(trainer, "wandb")
            or not trainer.is_world_process_zero()
        ):
            return

        import wandb

        if wandb.run is None:
            return
        if self._prediction_table is None:
            self._prediction_table = wandb.Table(
                columns=list(_WANDB_PREDICTION_COLUMNS),
                log_mode="INCREMENTAL",
            )
        if self._edit_table is None:
            self._edit_table = wandb.Table(
                columns=list(_WANDB_EDIT_COLUMNS),
                log_mode="INCREMENTAL",
            )

        self._prediction_table.add_data(
            *(row[column] for column in _WANDB_PREDICTION_COLUMNS)
        )
        for edit_idx, (input_edit, target_edit, predicted_edit) in enumerate(
            zip(
                row["input_edits"],
                row["target_edits"],
                row["predicted_edits"],
                strict=True,
            )
        ):
            self._edit_table.add_data(
                row["step"],
                row["epoch"],
                row["batch_row"],
                edit_idx,
                predicted_edit == target_edit,
                input_edit,
                target_edit,
                predicted_edit,
            )
        wandb.run.log(
            {
                "train/predictions": self._prediction_table,
                "train/edits": self._edit_table,
            },
            commit=False,
        )


class ReGenReportingStrategy:
    """Aggregate ReGen losses/gate metrics and render optional W&B examples."""

    def __init__(self) -> None:
        self._component_stats = _DistributedTensorAccumulator()
        self._gate_counts = _DistributedTensorAccumulator()
        self._prediction_tables = _WandbReGenPredictionTables()

    def should_capture(self, *, trainer, model) -> bool:
        return model.training and _reporting_is_enabled(trainer)

    def capture(
        self,
        *,
        trainer,
        model,
        batch: ReGenReportBatch,
    ) -> None:
        """Accumulate one ReGen microbatch for the next training log event."""
        if not self.should_capture(trainer=trainer, model=model):
            return

        copy_loss = _output_value(batch.outputs, "copy_loss")
        edit_loss = _output_value(batch.outputs, "edit_loss")
        token_loss = (
            batch.token_loss
            if batch.token_loss is not None
            else _output_value(batch.outputs, "token_loss")
        )
        component_losses = torch.stack(
            (
                copy_loss.detach().mean(),
                edit_loss.detach().mean(),
                token_loss.detach().mean(),
            )
        ).float()
        self._component_stats.add(
            torch.cat((component_losses, component_losses.new_ones(1)))
        )

        labels = batch.model_inputs.get("labels")
        if labels is None:
            return
        logits_to_keep = batch.model_inputs.get("logits_to_keep", 0)
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        sliced_labels = labels[:, slice_indices]
        attention_mask = batch.model_inputs.get("attention_mask")
        sliced_attention_mask = (
            attention_mask[:, slice_indices] if attention_mask is not None else None
        )
        logits = _output_value(batch.outputs, "logits")
        copy_mask, edit_mask = label_masks(
            labels=sliced_labels,
            attention_mask=sliced_attention_mask,
            vocab_size=logits.shape[-1],
            copy_token_id=batch.copy_token_id,
        )

        predicted_copy = (
            _output_value(batch.outputs, "copy_logits").detach().squeeze(-1).ge(0)
        )
        self._gate_counts.add(
            torch.stack(
                (
                    (predicted_copy & edit_mask).sum(),
                    (~predicted_copy & edit_mask).sum(),
                    edit_mask.sum(),
                    (~predicted_copy & copy_mask).sum(),
                    (predicted_copy & copy_mask).sum(),
                    copy_mask.sum(),
                )
            )
        )
        self._prediction_tables.capture(
            trainer=trainer,
            model_inputs=batch.model_inputs,
            sliced_labels=sliced_labels,
            sliced_attention_mask=sliced_attention_mask,
            edit_mask=edit_mask,
            slice_indices=slice_indices,
            token_logits=logits,
        )

    def flush(self, *, trainer, logs: dict[str, float]) -> None:
        """Reduce pending ReGen values into one training log event."""
        if "loss" not in logs:
            return

        component_stats = self._component_stats.reduce_and_reset(trainer)
        if component_stats is None:
            return
        component_means = component_stats[:3] / component_stats[3]
        logs.update(
            {
                "copy_loss": component_means[0].item(),
                "edit_loss": component_means[1].item(),
                "token_loss": component_means[2].item(),
            }
        )

        gate_counts = self._gate_counts.reduce_and_reset(trainer)
        if gate_counts is not None:
            edit_count = gate_counts[2].item()
            if edit_count > 0:
                logs.update(
                    {
                        "fnr": gate_counts[0].item() / edit_count,
                        "tpr": gate_counts[1].item() / edit_count,
                    }
                )
            copy_count = gate_counts[5].item()
            if copy_count > 0:
                logs.update(
                    {
                        "fpr": gate_counts[3].item() / copy_count,
                        "tnr": gate_counts[4].item() / copy_count,
                    }
                )
        self._prediction_tables.flush(trainer)


class ReplacementReGenReportingStrategy:
    """Report component losses and gate rates for the span-replacement objective.

    The parent ReGen reporter decodes story-aligned prediction tables from a
    ``[tokens, vocab]`` logits tensor. This objective has no such tensor: it
    supervises output slots on a second canvas pass, so the gate confusion is
    counted in the model's forward instead, at the fixed 0.5 threshold the
    checkpoint-selection metrics use.
    """

    def __init__(self) -> None:
        self._component_stats = _DistributedTensorAccumulator()
        self._gate_counts = _DistributedTensorAccumulator()

    def should_capture(self, *, trainer, model) -> bool:
        # Unlike the aligned reporter this does not check `report_to`: these
        # four scalars and four counters are the only training-time view of a
        # run whose loss is otherwise uninterpretable, and they are cheap
        # enough to keep in `trainer_state.json` with no W&B destination.
        del trainer
        return bool(model.training)

    def capture(self, *, trainer, model, batch: ReGenReportBatch) -> None:
        """Accumulate one replacement microbatch for the next log event."""
        if not self.should_capture(trainer=trainer, model=model):
            return
        token_loss = (
            batch.token_loss
            if batch.token_loss is not None
            else _output_value(batch.outputs, "token_loss")
        )
        component_losses = torch.stack(
            (
                _output_value(batch.outputs, "copy_loss").detach().mean(),
                _output_value(batch.outputs, "edit_loss").detach().mean(),
                token_loss.detach().mean(),
            )
        ).float()
        self._component_stats.add(
            torch.cat((component_losses, component_losses.new_ones(1)))
        )
        # [true edit, false edit, missed edit, true copy] at threshold 0.5.
        self._gate_counts.add(_output_value(batch.outputs, "counts").float())

    def flush(self, *, trainer, logs: dict[str, float]) -> None:
        """Reduce pending replacement values into one training log event."""
        if "loss" not in logs:
            return

        component_stats = self._component_stats.reduce_and_reset(trainer)
        if component_stats is None:
            return
        objective = getattr(
            trainer.accelerator.unwrap_model(trainer.model),
            "replacement_objective",
            None,
        )
        if objective is None:
            raise ValueError(
                "Replacement reporting requires a configured replacement objective"
            )
        component_means = component_stats[:3] / component_stats[3]
        logs.update({
            "copy_loss": component_means[0].item(),
            "edit_loss": component_means[1].item(),
            # Named for the objective, so ce and ctc runs stay distinguishable
            # in one W&B project.
            f"{objective}_loss": component_means[2].item(),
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


class VAEFormatReportingStrategy(VAEProfileReportingStrategy):
    """Report VAE diagnostics and globally averaged format margin losses."""

    _STAT_NAMES = (
        "loss_sum",
        "eligible",
        "present",
        "missing",
        "invalid_target",
        "unsupported_layout",
        "unsupported_encoding",
        "incomplete_span",
        "no_invalid_candidate",
    )

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._format_rule_totals = _DistributedTensorAccumulator()
        self._format_objective_totals = _DistributedTensorAccumulator()
        self._format_rule_keys: tuple[tuple[str, str], ...] | None = None

    def capture_format(self, *, model, result, weight: float) -> None:
        """Capture every training microbatch, including zero-coverage batches.

        Rule statistics have a fixed order on every rank. The first rule for
        each field is its shape check and supplies the field-level denominator.
        Semantic checks can have a narrower eligible population.
        """
        if not model.training:
            return
        keys = tuple(result.rule_keys)
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Format reporting requires unique, non-empty rule keys")
        if self._format_rule_keys is None:
            self._format_rule_keys = keys
        elif keys != self._format_rule_keys:
            raise ValueError("Format reporting rule order changed between batches")
        stats = result.stats
        if not isinstance(stats, Tensor) or stats.shape != (
            len(keys), len(self._STAT_NAMES)
        ):
            raise ValueError("Format reporting statistics have an invalid shape")
        loss = result.loss
        if not isinstance(loss, Tensor) or loss.numel() != 1:
            raise ValueError("Format reporting loss must be a scalar tensor")
        _validate_reporting_values((
            (torch.isfinite(stats).all(),
             FloatingPointError, "Format reporting received non-finite values"),
            (torch.isfinite(loss.detach()).all(),
             FloatingPointError, "Format reporting received non-finite values"),
        ))
        profile_count = result.profile_count
        if isinstance(profile_count, bool) or int(profile_count) <= 0:
            raise ValueError("Format reporting profile count must be positive")
        count = loss.detach().new_tensor(float(profile_count), dtype=torch.float64)
        loss_sum = loss.detach().reshape(()).double() * count
        self._format_objective_totals.add(
            torch.stack((loss_sum, loss_sum * weight, count))
        )
        self._format_rule_totals.add(stats.detach().double())

    def flush(self, *, trainer, logs: dict[str, float]) -> None:
        super().flush(trainer=trainer, logs=logs)
        if "loss" not in logs:
            return
        objective = self._format_objective_totals.reduce_and_reset(trainer)
        if objective is None:
            return
        stats = self._format_rule_totals.reduce_and_reset(trainer)
        if stats is None or self._format_rule_keys is None:
            raise RuntimeError("Format reporting accumulators are out of sync")
        loss_sum, weighted_sum, profile_count = objective.tolist()
        if profile_count <= 0:
            raise ValueError("Reduced format profile count must be positive")
        logs["vae_format_loss"] = loss_sum / profile_count
        logs["vae_weighted_format_loss"] = weighted_sum / profile_count

        field_sums: dict[str, float] = {}
        field_counts: dict[str, float] = {}
        for (field, rule), values in zip(
            self._format_rule_keys, stats.tolist(), strict=True
        ):
            rule_sum, eligible, present = values[:3]
            field_sums[field] = field_sums.get(field, 0.0) + rule_sum
            field_counts.setdefault(field, eligible)
            if eligible > 0:
                logs[f"profile_format_rule_loss/{field}/{rule}"] = rule_sum / eligible
            if present > 0:
                logs[f"profile_format_coverage/{field}/{rule}"] = eligible / present
            for name, value in zip(self._STAT_NAMES[1:], values[1:], strict=True):
                logs[f"profile_format_count/{field}/{rule}/{name}"] = value
        for field, count in field_counts.items():
            logs[f"profile_format_count/{field}"] = count
            if count > 0:
                logs[f"profile_format_loss/{field}"] = field_sums[field] / count
