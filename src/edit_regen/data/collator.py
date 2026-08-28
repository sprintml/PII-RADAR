"""Text-only data collation for Edit ReGen."""

from typing import Any, Dict, List, Mapping, Sequence

import torch
from transformers import DataCollatorForLanguageModeling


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


class ProfileTextDocumentDataCollator(TextDocumentDataCollator):
    """Pad profile tokens and their aligned structural annotations."""

    _ANNOTATION_FIELDS = ("profile_token_roles", "profile_field_ids")

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        normalized_features = []
        annotations = []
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
                    if key not in self._ANNOTATION_FIELDS
                }
            )
            annotations.append((roles, field_ids))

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
        return batch
