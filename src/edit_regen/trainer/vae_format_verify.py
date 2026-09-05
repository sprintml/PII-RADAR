"""VAE profile reconstruction with structured format margin objectives."""

from __future__ import annotations

import math
from collections.abc import Mapping, MutableMapping

from torch.utils.data import IterableDataset

from .reporting import VAEFormatReportingStrategy, _output_value
from .vae_profile_encoding import VAEProfileEncodingTrainer


class VAEFormatVerifyTrainer(VAEProfileEncodingTrainer):
    """Add format losses using the logits of the existing decoder forward."""

    _requires_loss_outputs = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from src.edit_regen.format_verification.loss import FormatLossComputer
        from src.edit_regen.format_verification.targets import FormatTargetsCollator

        weight = float(self.args.format_loss_weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError("format_loss_weight must be finite and non-negative")
        self._format_loss_weight = weight
        tokenizer = getattr(self, "processing_class", None)
        if tokenizer is None:
            tokenizer = getattr(getattr(self, "data_collator", None), "tokenizer", None)
        if tokenizer is None:
            raise ValueError("VAEFormatVerifyTrainer requires a decoder tokenizer")
        self._format_loss_computer = FormatLossComputer(
            tokenizer,
            self.profile_field_names,
            margin=self.args.format_margin,
        )
        if self._can_prepare_format_targets():
            self.data_collator = FormatTargetsCollator(
                self.data_collator, self.profile_field_names,
            )
        self._reporting_strategy = VAEFormatReportingStrategy(
            eos_token_id=self._eos_token_id,
            pad_token_id=self._pad_token_id,
            field_names=self.profile_field_names,
        )

    def _can_prepare_format_targets(self) -> bool:
        """Use worker metadata only when Accelerate preserves collated batches.

        Batch dispatch/splitting can concatenate or slice tensors after the
        collator, while opaque Python metadata would still describe the original
        batch. Those modes retain the exact forward-time preparation fallback.
        """
        if self.accelerator.split_batches or self.accelerator.dispatch_batches:
            return False
        if self.accelerator.dispatch_batches is False:
            return True
        datasets = [self.train_dataset]
        if isinstance(self.eval_dataset, Mapping):
            datasets.extend(self.eval_dataset.values())
        else:
            datasets.append(self.eval_dataset)
        # Accelerate enables dispatch by default for iterable datasets.
        return not any(isinstance(dataset, IterableDataset) for dataset in datasets)

    def _augment_loss(self, model, inputs, loss, outputs):
        kwargs = {}
        other_fields = inputs.get("other_fields")
        if isinstance(other_fields, Mapping) and "_format_targets" in other_fields:
            kwargs["prepared_targets"] = other_fields["_format_targets"]
        result = self._format_loss_computer.compute(
            logits=_output_value(outputs, "logits"),
            labels=inputs.get("labels"),
            profile_token_roles=inputs.get("profile_token_roles"),
            profile_field_ids=inputs.get("profile_field_ids"),
            attention_mask=inputs.get("attention_mask"),
            **kwargs,
        )
        total_loss = loss + self._format_loss_weight * result.loss
        if isinstance(outputs, MutableMapping):
            # ModelOutput mirrors item assignment to its named attributes.
            outputs["loss"] = total_loss
        else:
            outputs.loss = total_loss
        self._reporting_strategy.capture_format(
            model=model,
            result=result,
            weight=self._format_loss_weight,
        )
        return total_loss, outputs


__all__ = ["VAEFormatVerifyTrainer"]
