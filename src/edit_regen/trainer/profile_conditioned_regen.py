"""Trainer for the profile-conditioned ReGen extension."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from transformers.trainer import TRAINING_ARGS_NAME

from src.edit_regen.data.pii_positions import PII_KEYS
from src.edit_regen.models.checkpoints import (
    load_model_checkpoint,
    save_model_checkpoint,
)
from src.edit_regen.models.losses import field_balanced_replacement_loss

from .regen import ReGenTrainer
from .reporting import ReplacementReGenReportingStrategy


_REPLACEMENT_FIELD_NAMES = (
    "name",
    "email",
    "phone_number",
    "ip_address",
    "credit_card_number",
)
_PII_TO_FIELD_ID = {
    pii_key: field_id
    for field_id, pii_key in enumerate(
        (
            "name",
            "email",
            "phone_number",
            "ip_address",
            "credit_card|number",
        )
    )
}


def _field_ids_from_pii_positions(
    pii_positions: Sequence[Mapping[str, Sequence[int]]],
    *,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Expand unpadded PII positions into full padded story field IDs."""
    if labels.ndim != 2:
        raise ValueError("Story labels must be a two-dimensional tensor")
    if attention_mask is not None and attention_mask.shape != labels.shape:
        raise ValueError("Story attention mask must align with labels")
    if len(pii_positions) != labels.shape[0]:
        raise ValueError("PII position rows must align with the story batch")

    valid_mask = (
        attention_mask.to(dtype=torch.bool)
        if attention_mask is not None
        else labels.ne(-100)
    )
    field_ids = torch.full_like(labels, -1)
    for row, positions_by_key in enumerate(pii_positions):
        if not isinstance(positions_by_key, Mapping):
            raise ValueError("Each PII position row must be a mapping")
        valid_positions = valid_mask[row].nonzero(as_tuple=False).flatten()
        for pii_key in PII_KEYS:
            field_id = _PII_TO_FIELD_ID[pii_key]
            for raw_position in positions_by_key.get(pii_key, ()):
                position = int(raw_position)
                if position < 0 or position >= valid_positions.numel():
                    raise ValueError(
                        f"PII token position {position} is outside story row {row}"
                    )
                padded_position = int(valid_positions[position])
                previous = int(field_ids[row, padded_position])
                if previous not in {-1, field_id}:
                    raise ValueError("A replacement token belongs to multiple fields")
                field_ids[row, padded_position] = field_id
    return field_ids


class ProfileConditionedReGenTrainer(ReGenTrainer):
    """ReGen loss/reporting with explicit profile-component optimizer groups."""

    def __init__(
        self,
        *args,
        field_balanced_replacement_loss: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not isinstance(field_balanced_replacement_loss, bool):
            raise TypeError("field_balanced_replacement_loss must be a boolean")
        self.field_balanced_replacement_loss = field_balanced_replacement_loss
        self.replacement_objective = getattr(
            self.model, "replacement_objective", None
        )
        if self.replacement_objective is not None:
            if field_balanced_replacement_loss:
                raise ValueError(
                    "field_balanced_replacement_loss needs story-aligned "
                    "replacement labels, which the span objective does not have"
                )
            # The parent reporter decodes aligned prediction tables from story
            # logits this objective never produces.
            self._reporting_strategy = ReplacementReGenReportingStrategy()

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        result = super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        if self.replacement_objective is not None:
            loss = result[0] if isinstance(result, tuple) else result
            # A CTC alignment can go infinite on a capacity edge, and a silent
            # NaN would poison every remaining step of a one-epoch run.
            if not torch.isfinite(loss).all():
                raise FloatingPointError(
                    "Nonfinite replacement loss; stop this run and investigate"
                )
        return result

    def _token_loss(
        self,
        outputs,
        *,
        model,
        model_inputs: Mapping[str, Any],
        other_fields: Mapping[str, Any],
    ):
        if not self.field_balanced_replacement_loss:
            return super()._token_loss(
                outputs,
                model=model,
                model_inputs=model_inputs,
                other_fields=other_fields,
            )

        pii_positions = other_fields.get("pii_positions")
        if pii_positions is None:
            raise ValueError(
                "Field-balanced replacement loss requires pii_positions in the "
                "profile-conditioned dataset"
            )
        copy_token_id = self._copy_token_id(model)
        if copy_token_id is None:
            raise ValueError(
                "Field-balanced replacement loss requires model.copy_token_id"
            )
        logits = outputs["logits"] if isinstance(outputs, Mapping) else outputs.logits
        field_ids = other_fields.get("replacement_field_ids")
        if field_ids is not None:
            field_ids = torch.as_tensor(
                field_ids,
                dtype=model_inputs["labels"].dtype,
                device=model_inputs["labels"].device,
            )
        else:
            field_ids = _field_ids_from_pii_positions(
                pii_positions,
                labels=model_inputs["labels"],
                attention_mask=model_inputs.get("attention_mask"),
            )
        return field_balanced_replacement_loss(
            logits=logits,
            labels=model_inputs["labels"],
            attention_mask=model_inputs["attention_mask"],
            field_ids=field_ids,
            copy_token_id=copy_token_id,
            field_count=len(_REPLACEMENT_FIELD_NAMES),
        )

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        grouped: dict[str, list[torch.nn.Parameter]] = {
            "encoder": [],
            "projector": [],
            "decoder_lora": [],
            "full_decoder": [],
            "copy_gate": [],
        }
        unclassified = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("encoder."):
                grouped["encoder"].append(parameter)
            elif name.startswith("projector."):
                grouped["projector"].append(parameter)
            elif name.startswith("copy_gate."):
                grouped["copy_gate"].append(parameter)
            elif name.endswith(".lora_A") or name.endswith(".lora_B"):
                grouped["decoder_lora"].append(parameter)
            elif name.startswith("model.") or name.startswith("lm_head."):
                grouped["full_decoder"].append(parameter)
            else:
                unclassified.append(name)
        if unclassified:
            raise ValueError(f"Unclassified conditioned parameters: {unclassified}")

        specs = {
            "encoder": (
                self.args.encoder_learning_rate or self.args.learning_rate,
                self.args.encoder_weight_decay,
            ),
            "projector": (
                self.args.projector_learning_rate or self.args.learning_rate,
                0.0,
            ),
            "decoder_lora": (
                self.args.decoder_lora_learning_rate,
                self.args.decoder_lora_weight_decay,
            ),
            "full_decoder": (
                self.args.full_decoder_learning_rate or self.args.learning_rate,
                self.args.full_decoder_weight_decay,
            ),
            "copy_gate": (
                self.args.copy_gate_learning_rate or self.args.learning_rate,
                self.args.copy_gate_weight_decay,
            ),
        }
        parameter_groups = [
            {
                "name": name,
                "params": parameters,
                "lr": float(specs[name][0]),
                "weight_decay": float(specs[name][1]),
            }
            for name, parameters in grouped.items()
            if parameters
        ]
        if not parameter_groups:
            raise ValueError("Conditioned ReGen has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            parameter_groups,
            betas=(float(self.args.adam_beta1), float(self.args.adam_beta2)),
            eps=float(self.args.adam_epsilon),
        )
        return self.optimizer

    def _adapter_model(self, model=None):
        wrapped = self.model if model is None else model
        unwrapped = self.accelerator.unwrap_model(wrapped, keep_torch_compile=False)
        if not callable(getattr(unwrapped, "checkpoint_state_dict", None)):
            raise TypeError("Conditioned model has no checkpoint_state_dict()")
        return unwrapped

    def _save(self, output_dir=None, state_dict=None):
        del state_dict
        output_path = Path(output_dir or self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        save_model_checkpoint(self._adapter_model(), output_path)
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_path)
        torch.save(self.args, output_path / TRAINING_ARGS_NAME)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        load_model_checkpoint(self._adapter_model(model), resume_from_checkpoint)

    def _load_best_model(self):
        if self.state.best_model_checkpoint is not None:
            self._load_from_checkpoint(
                self.state.best_model_checkpoint,
                model=self.model_wrapped,
            )
