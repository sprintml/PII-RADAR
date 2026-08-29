"""Text-only data collation for Edit ReGen."""

from typing import Any, Dict, List, Mapping, Sequence

import torch
from transformers import DataCollatorForLanguageModeling


def _pad_aligned_sequences(
    sequences: Sequence[Sequence[int]],
    *,
    pad_token_id: int,
    padding_side: str,
    masks: Sequence[Sequence[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad token sequences and their explicit/default attention masks."""
    if not sequences:
        raise ValueError("Cannot collate an empty feature batch")
    if padding_side not in {"left", "right"}:
        raise ValueError(f"Unsupported padding side {padding_side!r}")
    normalized = [list(values) for values in sequences]
    if any(not values for values in normalized):
        raise ValueError("Token sequences must be non-empty")
    normalized_masks = (
        [[1] * len(values) for values in normalized]
        if masks is None
        else [list(mask) for mask in masks]
    )
    if len(normalized_masks) != len(normalized) or any(
        len(values) != len(mask)
        for values, mask in zip(normalized, normalized_masks, strict=True)
    ):
        raise ValueError("Token IDs and attention masks must be aligned")
    maximum = max(map(len, normalized))
    ids = torch.full(
        (len(normalized), maximum), int(pad_token_id), dtype=torch.long
    )
    attention = torch.zeros((len(normalized), maximum), dtype=torch.long)
    for row, (values, mask) in enumerate(
        zip(normalized, normalized_masks, strict=True)
    ):
        target = (
            slice(maximum - len(values), None)
            if padding_side == "left"
            else slice(0, len(values))
        )
        ids[row, target] = torch.as_tensor(values, dtype=torch.long)
        attention[row, target] = torch.as_tensor(mask, dtype=torch.long)
    return ids, attention


class TextDocumentDataCollator(DataCollatorForLanguageModeling):
    """Pad/text-collate model inputs and keep non-model fields separately."""

    def __init__(
        self,
        tokenizer,
        mlm: bool = False,
        **kwargs,
    ):
        super().__init__(tokenizer=tokenizer, mlm=mlm, **kwargs)
        self._model_fields = set(tokenizer.model_input_names or [])
        self._model_fields.update({"labels"})

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty feature batch")
        model_features: List[Dict[str, Any]] = []
        other_fields: Dict[str, list] = {}

        for feature in features:
            if not isinstance(feature, Mapping):
                model_features.append(feature)
                continue

            model_features.append(
                {
                    k: v
                    for k, v in feature.items()
                    if k in self._model_fields and k != "labels"
                }
            )
            for k, v in feature.items():
                if k not in self._model_fields:
                    other_fields.setdefault(k, []).append(v)

        batch = super().__call__(model_features)

        if other_fields:
            batch["other_fields"] = other_fields
        return batch


class RegenTextDocumentDataCollator(TextDocumentDataCollator):
    """Pad inputs and aligned ReGen targets without shifting the labels."""

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        batch = super().__call__(features)
        for row_index, feature in enumerate(features):
            if not isinstance(feature, Mapping) or feature.get("labels") is None:
                continue

            labels = feature["labels"]
            input_ids = feature.get("input_ids")
            if input_ids is None or len(labels) != len(input_ids):
                raise ValueError(
                    "Explicit labels must have the same length as their input_ids"
                )

            label_tensor = torch.as_tensor(
                labels,
                dtype=batch["labels"].dtype,
                device=batch["labels"].device,
            )
            batch["labels"][row_index].fill_(-100)
            if label_tensor.numel() == 0:
                continue
            if self.tokenizer.padding_side == "left":
                batch["labels"][row_index, -len(label_tensor) :] = label_tensor
            else:
                batch["labels"][row_index, : len(label_tensor)] = label_tensor

        if batch["input_ids"].shape != batch["labels"].shape:
            raise ValueError(
                "ReGen input_ids and labels must have matching batch and sequence "
                "dimensions"
            )
        return batch


class ProfileConditionedRegenDataCollator(RegenTextDocumentDataCollator):
    """Collate left-padded ReGen stories and right-padded target profiles."""

    _ENCODER_FIELDS = ("encoder_input_ids", "encoder_attention_mask")

    def __init__(self, *args, encoder_tokenizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        if encoder_tokenizer is None or encoder_tokenizer.pad_token_id is None:
            raise ValueError("Conditioned ReGen requires an encoder tokenizer with PAD")
        self.encoder_tokenizer = encoder_tokenizer

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        normalized = []
        encoder_features = []
        for feature in features:
            if not isinstance(feature, Mapping):
                raise TypeError("Conditioned ReGen features must be mappings")
            try:
                encoder_ids = list(feature["encoder_input_ids"])
            except KeyError as error:
                raise ValueError("Feature is missing encoder_input_ids") from error
            encoder_mask = list(
                feature.get("encoder_attention_mask", [1] * len(encoder_ids))
            )
            if not encoder_ids or len(encoder_ids) != len(encoder_mask):
                raise ValueError("Encoder IDs and mask must be non-empty and aligned")
            normalized.append(
                {
                    key: value
                    for key, value in feature.items()
                    if key not in self._ENCODER_FIELDS
                }
            )
            encoder_features.append((encoder_ids, encoder_mask))

        batch = super().__call__(normalized)
        encoder_ids_batch, encoder_mask_batch = _pad_aligned_sequences(
            [values for values, _ in encoder_features],
            masks=[mask for _, mask in encoder_features],
            pad_token_id=int(self.encoder_tokenizer.pad_token_id),
            padding_side=self.encoder_tokenizer.padding_side,
        )
        batch["encoder_input_ids"] = encoder_ids_batch
        batch["encoder_attention_mask"] = encoder_mask_batch
        return batch


class ProfileTextDocumentDataCollator(TextDocumentDataCollator):
    """Pad profile tokens and their aligned structural annotations."""

    _ANNOTATION_FIELDS = ("profile_token_roles", "profile_field_ids")
    _ENCODER_FIELDS = ("encoder_input_ids", "encoder_attention_mask")

    def __init__(self, *args, encoder_tokenizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.encoder_tokenizer = encoder_tokenizer

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        normalized_features = []
        annotations = []
        encoder_features = []
        for feature in features:
            if not isinstance(feature, Mapping):
                raise TypeError("Profile features must be mappings")
            try:
                roles = feature["profile_token_roles"]
                field_ids = feature["profile_field_ids"]
                input_ids = feature["input_ids"]
            except KeyError as error:
                raise ValueError(
                    f"Profile feature is missing {error.args[0]!r}"
                ) from error
            if len(roles) != len(input_ids) or len(field_ids) != len(input_ids):
                raise ValueError(
                    "Profile annotations must have the same length as input_ids"
                )
            normalized_features.append(
                {
                    key: value
                    for key, value in feature.items()
                    if key not in self._ANNOTATION_FIELDS + self._ENCODER_FIELDS
                }
            )
            annotations.append((roles, field_ids))
            encoder_ids = feature.get("encoder_input_ids")
            encoder_mask = feature.get("encoder_attention_mask")
            if encoder_ids is None:
                if encoder_mask is not None:
                    raise ValueError(
                        "encoder_attention_mask requires encoder_input_ids"
                    )
                encoder_features.append(None)
            else:
                mask = (
                    [1] * len(encoder_ids)
                    if encoder_mask is None
                    else list(encoder_mask)
                )
                if len(mask) != len(encoder_ids):
                    raise ValueError(
                        "encoder inputs and attention mask must have equal length"
                    )
                encoder_features.append((list(encoder_ids), mask))

        paired = [feature is not None for feature in encoder_features]
        if any(paired) and not all(paired):
            raise ValueError("Cannot mix paired and legacy profile features")

        batch = super().__call__(normalized_features)
        shape = batch["input_ids"].shape
        roles_batch = torch.zeros(shape, dtype=torch.long)
        field_ids_batch = torch.full(shape, -1, dtype=torch.long)
        for row_index, (roles, field_ids) in enumerate(annotations):
            length = len(roles)
            target = slice(shape[1] - length, None) if (
                self.tokenizer.padding_side == "left"
            ) else slice(0, length)
            roles_batch[row_index, target] = torch.as_tensor(roles, dtype=torch.long)
            field_ids_batch[row_index, target] = torch.as_tensor(
                field_ids,
                dtype=torch.long,
            )
        batch["profile_token_roles"] = roles_batch
        batch["profile_field_ids"] = field_ids_batch
        if all(paired):
            if self.encoder_tokenizer is None:
                raise ValueError(
                    "Paired profile features require an encoder tokenizer"
                )
            pad_token_id = self.encoder_tokenizer.pad_token_id
            if pad_token_id is None:
                raise ValueError("encoder tokenizer must define pad_token_id")
            encoder_ids_batch, encoder_mask_batch = _pad_aligned_sequences(
                [encoder_ids for encoder_ids, _ in encoder_features],
                masks=[encoder_mask for _, encoder_mask in encoder_features],
                pad_token_id=int(pad_token_id),
                padding_side=self.encoder_tokenizer.padding_side,
            )
            batch["encoder_input_ids"] = encoder_ids_batch
            batch["encoder_attention_mask"] = encoder_mask_batch
        else:
            # Legacy Qwen-only caches remain valid for scratch checkpoints while
            # the model interface is always explicit and dual-input capable.
            batch["encoder_input_ids"] = batch["input_ids"].clone()
            batch["encoder_attention_mask"] = batch["attention_mask"].clone()
        return batch
