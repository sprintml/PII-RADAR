"""Specialized trainer for regenerative language models."""

from collections.abc import Mapping

import torch
from transformers import Trainer
from transformers.trainer_utils import has_length

from src.edit_regen.models.losses import label_masks

from .reporting import WandbPredictionReporter
from .sampling import PrecomputedLengthGroupedSampler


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
        self._prediction_reporter = WandbPredictionReporter()

    def _get_train_sampler(self, train_dataset=None):
        if (
            train_dataset is None
            or not has_length(train_dataset)
            or self.args.train_sampling_strategy != "group_by_length"
        ):
            return super()._get_train_sampler(train_dataset)

        model_input_name = (
            self.processing_class.model_input_names[0]
            if self.processing_class is not None
            else None
        )
        return PrecomputedLengthGroupedSampler(
            self.args.train_batch_size * self.args.gradient_accumulation_steps,
            dataset=train_dataset,
            model_input_name=model_input_name,
        )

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
                copy_mask, edit_mask = label_masks(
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
                self._prediction_reporter.capture(
                    trainer=self,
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

            self._prediction_reporter.flush(self)

        super().log(logs, start_time)
