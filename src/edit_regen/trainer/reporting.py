"""Task-specific training reporting strategies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import torch
from torch import Tensor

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


@dataclass(frozen=True)
class ReGenReportBatch:
    """Model inputs and outputs needed by the ReGen reporting strategy."""

    model_inputs: Mapping[str, Any]
    outputs: object
    copy_token_id: int | None


@dataclass(frozen=True)
class ProfileReportBatch:
    """Dense causal outputs and raw padded targets for profile reporting."""

    outputs: object
    labels: Tensor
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
        token_loss = _output_value(batch.outputs, "token_loss")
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


class ProfileReportingStrategy:
    """Report overall, key, value, and exact-match metrics for profiles."""

    def __init__(self) -> None:
        self._metric_counts = _DistributedTensorAccumulator()
        self._field_value_counts = _DistributedTensorAccumulator()
        self._field_names: tuple[str, ...] | None = None
        self._field_marker_ids: tuple[int, ...] | None = None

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

    @staticmethod
    def _unwrapped_model(trainer, model):
        """Return the profile model that owns marker-token metadata."""
        unwrap_model = getattr(trainer.accelerator, "unwrap_model", None)
        if not callable(unwrap_model):
            return model
        try:
            return unwrap_model(model, keep_torch_compile=False)
        except TypeError:
            return unwrap_model(model)

    @staticmethod
    def _token_ids(values, *, device: torch.device) -> Tensor | None:
        """Normalize one model/tokenizer token-ID setting for mask creation."""
        if values is None:
            return None
        token_ids = torch.as_tensor(values, device=device, dtype=torch.long).flatten()
        return token_ids if token_ids.numel() else None

    def _key_and_value_masks(
        self,
        *,
        trainer,
        model,
        packed_labels: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Partition valid profile targets into field markers and PII values."""
        profile_model = self._unwrapped_model(trainer, model)
        key_token_ids = self._token_ids(
            getattr(profile_model, "profile_token_ids", None),
            device=packed_labels.device,
        )
        if key_token_ids is None:
            empty_mask = torch.zeros_like(valid_mask)
            return empty_mask, empty_mask

        key_mask = valid_mask & torch.isin(packed_labels, key_token_ids)
        value_mask = valid_mask & ~key_mask

        tokenizer = getattr(trainer, "processing_class", None)
        eos_token_ids = getattr(tokenizer, "eos_token_id", None)
        if eos_token_ids is None:
            config = getattr(profile_model, "config", None)
            eos_token_ids = getattr(config, "eos_token_id", None)
        eos_token_ids = self._token_ids(
            eos_token_ids,
            device=packed_labels.device,
        )
        if eos_token_ids is not None:
            value_mask &= ~torch.isin(packed_labels, eos_token_ids)
        return key_mask, value_mask

    def _profile_fields(
        self,
        *,
        trainer,
        model,
        device: torch.device,
    ) -> tuple[tuple[str, ...], Tensor] | None:
        """Return stable W&B field names and their registered marker IDs."""
        if not _reporting_is_enabled(trainer, "wandb"):
            return None
        profile_model = self._unwrapped_model(trainer, model)
        mapping = getattr(profile_model, "profile_token_mapping", None)
        if not isinstance(mapping, Mapping) or not mapping:
            return None

        markers = tuple(
            (str(marker), int(token_id))
            for marker, token_id in mapping.items()
        )
        names = tuple(
            marker[1:-1].lower()
            if marker.startswith("[") and marker.endswith("]")
            else marker.lower()
            for marker, _ in markers
        )
        marker_ids = tuple(token_id for _, token_id in markers)
        if len(set(names)) != len(names) or len(set(marker_ids)) != len(marker_ids):
            raise ValueError("Profile field names and marker token IDs must be unique")

        if self._field_names is None:
            self._field_names = names
            self._field_marker_ids = marker_ids
        elif names != self._field_names or marker_ids != self._field_marker_ids:
            raise ValueError("Profile field marker mapping changed during training")
        return names, torch.tensor(marker_ids, device=device, dtype=torch.long)

    def _capture_field_value_counts(
        self,
        *,
        trainer,
        model,
        packed_labels: Tensor,
        key_mask: Tensor,
        value_mask: Tensor,
        correct_mask: Tensor,
    ) -> None:
        """Accumulate value-token correctness under the preceding field marker."""
        fields = self._profile_fields(
            trainer=trainer,
            model=model,
            device=packed_labels.device,
        )
        if fields is None:
            return
        _, marker_ids = fields

        positions = torch.arange(
            packed_labels.shape[1],
            device=packed_labels.device,
        ).unsqueeze(0)
        marker_positions = torch.where(
            key_mask,
            positions.expand_as(packed_labels),
            positions.new_full(packed_labels.shape, -1),
        )
        preceding_marker_positions = marker_positions.cummax(dim=1).values
        has_preceding_marker = preceding_marker_positions.ge(0)
        preceding_marker_ids = packed_labels.gather(
            dim=1,
            index=preceding_marker_positions.clamp_min(0),
        )
        field_masks = (
            (value_mask & has_preceding_marker).unsqueeze(0)
            & preceding_marker_ids.unsqueeze(0).eq(marker_ids.view(-1, 1, 1))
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
        if not isinstance(logits, Tensor) or logits.ndim != 3:
            raise ValueError(
                "Profile model outputs must contain dense logits with shape "
                "[batch, max_valid_sequence + 1, vocabulary]"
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
        expected_logit_length = max_valid_length + 1
        if logits.shape[1] != expected_logit_length:
            raise ValueError(
                "Profile logits sequence dimension must equal the longest "
                "attention-valid label sequence plus one; "
                f"expected {expected_logit_length}, got {logits.shape[1]}"
            )

        packed_labels = labels.new_full(
            (labels.shape[0], max_valid_length),
            -100,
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

        predicted_ids = logits[:, :-1].detach().argmax(dim=-1)
        packed_labels = packed_labels.to(device=predicted_ids.device)
        valid_mask = packed_labels.ne(-100)
        correct_mask = predicted_ids.eq(packed_labels)

        key_mask, value_mask = self._key_and_value_masks(
            trainer=trainer,
            model=model,
            packed_labels=packed_labels,
            valid_mask=valid_mask,
        )
        self._capture_field_value_counts(
            trainer=trainer,
            model=model,
            packed_labels=packed_labels,
            key_mask=key_mask,
            value_mask=value_mask,
            correct_mask=correct_mask,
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
                self._field_names is None
                or field_value_counts.shape != (len(self._field_names), 2)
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
