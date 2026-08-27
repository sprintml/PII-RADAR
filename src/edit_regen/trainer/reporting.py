"""Optional prediction rendering and Weights & Biases reporting."""

from __future__ import annotations

import torch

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


def _decode(tokenizer, token_ids: torch.Tensor) -> str:
    """Decode one token sequence without cleanup or special tokens."""
    return tokenizer.decode(
        token_ids.detach().cpu().tolist(),
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def _edit_spans(edit_mask: torch.Tensor) -> list[slice]:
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
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    edit_mask: torch.Tensor,
    token_logits: torch.Tensor,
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


class WandbPredictionReporter:
    """Capture one editable sample at its own cadence and report it to W&B."""

    def __init__(self) -> None:
        self._pending_row = None
        self._prediction_table = None
        self._edit_table = None

    @staticmethod
    def _is_enabled(trainer) -> bool:
        report_to = trainer.args.report_to
        if isinstance(report_to, str):
            return report_to == "wandb"
        return "wandb" in (report_to or [])

    @staticmethod
    def _is_capture_step(trainer) -> bool:
        steps = getattr(trainer.args, "prediction_logging_steps", None)
        if steps is None:
            return False
        # compute_loss runs before Trainer increments the optimizer step.
        return (trainer.state.global_step + 1) % steps == 0

    def capture(
        self,
        *,
        trainer,
        model_inputs,
        get_output,
        sliced_labels,
        sliced_attention_mask,
        edit_mask,
        slice_indices,
    ) -> None:
        """Retain an editable rank-zero example when a table log is due."""
        if (
            self._pending_row is not None
            or not self._is_enabled(trainer)
            or not self._is_capture_step(trainer)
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
            token_logits=get_output("logits").detach()[0],
        )
        row["batch_row"] = batch_row
        self._pending_row = row

    def flush(self, trainer) -> None:
        """Append the pending comparison to incremental W&B tables."""
        row = self._pending_row
        self._pending_row = None
        if (
            row is None
            or not self._is_enabled(trainer)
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
            trainer.state.global_step,
            trainer.state.epoch,
            *(row[column] for column in _WANDB_PREDICTION_COLUMNS[2:]),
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
                trainer.state.global_step,
                trainer.state.epoch,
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
