"""Specialized trainer for regenerative language models."""

from collections.abc import Mapping

import torch
from transformers import Trainer

from src.edit_regen.models.regen import _label_masks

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
    """Decode one token sequence without tokenizer cleanup or special tokens."""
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


class ReGenTrainer(Trainer):
    """Trainer that optimizes a weighted combination of three model losses."""

    def __init__(
        self,
        *args,
        lambda_copy: float = 1.0,
        lambda_edit: float = 1.0,
        lambda_token: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # ReGenLM.forward accepts **kwargs for model compatibility, not because
        # this trainer's mean loss handles Trainer's num_items_in_batch.
        self.model_accepts_loss_kwargs = False
        self.lambda_copy = lambda_copy
        self.lambda_edit = lambda_edit
        self.lambda_token = lambda_token
        self._component_loss_sums = None
        self._component_loss_count = 0
        self._gate_metric_counts = None
        self._pending_prediction_row = None
        self._wandb_prediction_table = None
        self._wandb_edit_table = None

    def _reports_to_wandb(self) -> bool:
        report_to = self.args.report_to
        if isinstance(report_to, str):
            return report_to == "wandb"
        return "wandb" in (report_to or [])

    def _copy_token_id(self, model) -> int | None:
        """Resolve the copy token through distributed wrappers when necessary."""
        sources = (
            model,
            getattr(model, "module", None),
            getattr(self, "model", None),
            getattr(self, "processing_class", None),
        )
        for source in sources:
            copy_token_id = getattr(source, "copy_token_id", None)
            if copy_token_id is not None:
                return int(copy_token_id)
        return None

    def _capture_prediction_row(
        self,
        model_inputs,
        get_output,
        sliced_labels,
        sliced_attention_mask,
        edit_mask,
        slice_indices,
    ) -> None:
        """Retain the first editable rank-zero example in a logging interval."""
        if self._pending_prediction_row is not None or not self._reports_to_wandb():
            return

        tokenizer = getattr(self, "processing_class", None)
        if tokenizer is None or not self.is_world_process_zero():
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
        self._pending_prediction_row = row

    def _log_prediction_row_to_wandb(self) -> None:
        """Add the pending comparison to incremental sequence and edit tables."""
        row = self._pending_prediction_row
        self._pending_prediction_row = None
        if (
            row is None
            or not self._reports_to_wandb()
            or not self.is_world_process_zero()
        ):
            return

        import wandb

        if wandb.run is None:
            return
        if self._wandb_prediction_table is None:
            self._wandb_prediction_table = wandb.Table(
                columns=list(_WANDB_PREDICTION_COLUMNS),
                log_mode="INCREMENTAL",
            )
        if self._wandb_edit_table is None:
            self._wandb_edit_table = wandb.Table(
                columns=list(_WANDB_EDIT_COLUMNS),
                log_mode="INCREMENTAL",
            )

        self._wandb_prediction_table.add_data(
            self.state.global_step,
            self.state.epoch,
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
            self._wandb_edit_table.add_data(
                self.state.global_step,
                self.state.epoch,
                row["batch_row"],
                edit_idx,
                predicted_edit == target_edit,
                input_edit,
                target_edit,
                predicted_edit,
            )
        wandb.run.log(
            {
                "train/predictions": self._wandb_prediction_table,
                "train/edits": self._wandb_edit_table,
            },
            commit=False,
        )

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        model_inputs = dict(inputs)
        model_inputs.pop("other_fields", None)
        outputs = model(**model_inputs)
        get_loss = (
            outputs.__getitem__
            if isinstance(outputs, Mapping)
            else lambda name: getattr(outputs, name)
        )
        copy_loss = get_loss("copy_loss")
        edit_loss = get_loss("edit_loss")
        token_loss = get_loss("token_loss")
        loss = self.lambda_copy * copy_loss
        loss += self.lambda_edit * edit_loss
        loss += self.lambda_token * token_loss

        if self.args.report_to and model.training:
            component_losses = torch.stack(
                (
                    copy_loss.detach().mean(),
                    edit_loss.detach().mean(),
                    token_loss.detach().mean(),
                )
            ).float()
            if self._component_loss_sums is None:
                self._component_loss_sums = component_losses
            else:
                self._component_loss_sums += component_losses
            self._component_loss_count += 1

            labels = model_inputs.get("labels")
            if labels is not None:
                logits_to_keep = model_inputs.get("logits_to_keep", 0)
                slice_indices = (
                    slice(-logits_to_keep, None)
                    if isinstance(logits_to_keep, int)
                    else logits_to_keep
                )
                sliced_labels = labels[:, slice_indices]
                attention_mask = model_inputs.get("attention_mask")
                sliced_attention_mask = (
                    attention_mask[:, slice_indices]
                    if attention_mask is not None
                    else None
                )
                copy_mask, edit_mask = _label_masks(
                    labels=sliced_labels,
                    attention_mask=sliced_attention_mask,
                    vocab_size=get_loss("logits").shape[-1],
                    copy_token_id=self._copy_token_id(model),
                )
                predicted_copy = get_loss("copy_logits").detach().squeeze(-1).ge(0)
                false_negatives = (predicted_copy & edit_mask).sum()
                true_positives = (~predicted_copy & edit_mask).sum()
                false_positives = (~predicted_copy & copy_mask).sum()
                true_negatives = (predicted_copy & copy_mask).sum()
                gate_metric_counts = torch.stack(
                    (
                        false_negatives,
                        true_positives,
                        edit_mask.sum(),
                        false_positives,
                        true_negatives,
                        copy_mask.sum(),
                    )
                )
                if self._gate_metric_counts is None:
                    self._gate_metric_counts = gate_metric_counts
                else:
                    self._gate_metric_counts += gate_metric_counts
                self._capture_prediction_row(
                    model_inputs=model_inputs,
                    get_output=get_loss,
                    sliced_labels=sliced_labels,
                    sliced_attention_mask=sliced_attention_mask,
                    edit_mask=edit_mask,
                    slice_indices=slice_indices,
                )

        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        if (
            "loss" in logs
            and self.args.report_to
            and self._component_loss_sums is not None
        ):
            component_stats = torch.cat(
                (
                    self._component_loss_sums,
                    self._component_loss_sums.new_tensor([self._component_loss_count]),
                )
            ).unsqueeze(0)
            component_stats = self.accelerator.gather(component_stats).sum(dim=0)
            component_means = component_stats[:3] / component_stats[3]
            logs.update(
                {
                    "copy_loss": component_means[0].item(),
                    "edit_loss": component_means[1].item(),
                    "token_loss": component_means[2].item(),
                }
            )
            if self._gate_metric_counts is not None:
                gate_metric_counts = self.accelerator.gather(
                    self._gate_metric_counts.unsqueeze(0)
                ).sum(dim=0)
                edit_count = gate_metric_counts[2].item()
                if edit_count > 0:
                    logs.update(
                        {
                            "fnr": gate_metric_counts[0].item() / edit_count,
                            "tpr": gate_metric_counts[1].item() / edit_count,
                        }
                    )
                copy_count = gate_metric_counts[5].item()
                if copy_count > 0:
                    logs.update(
                        {
                            "fpr": gate_metric_counts[3].item() / copy_count,
                            "tnr": gate_metric_counts[4].item() / copy_count,
                        }
                    )

            self._component_loss_sums = None
            self._component_loss_count = 0
            self._gate_metric_counts = None

            self._log_prediction_row_to_wandb()

        super().log(logs, start_time)
