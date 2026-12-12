"""Text-only data collation for PII-RADAR."""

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


class RadarTextDocumentDataCollator(TextDocumentDataCollator):
    """Pad inputs and aligned PII-RADAR targets without shifting the labels."""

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
                "PII-RADAR input_ids and labels must have matching batch and sequence "
                "dimensions"
            )
        return batch


class ProfileConditionedRadarDataCollator(RadarTextDocumentDataCollator):
    """Collate left-padded PII-RADAR rows and their ragged replacement targets.

    Training rows carry ``edit_spans``: one variable-length replacement target
    per edited span, in source coordinates. The list is ragged, so it stays a
    plain Python list beside the padded tensors, and it is a *model* input.
    Detection benchmarks have no spans and collate without them.
    """

    _SPAN_FIELD = "edit_spans"

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        normalized = []
        spans = []
        for feature in features:
            if not isinstance(feature, Mapping):
                raise TypeError("PII-RADAR features must be mappings")
            if self._SPAN_FIELD in feature:
                spans.append(list(feature[self._SPAN_FIELD]))
            normalized.append(
                {key: value for key, value in feature.items() if key != self._SPAN_FIELD}
            )
        if spans and len(spans) != len(features):
            raise ValueError("Either every feature carries edit_spans or none does")

        batch = super().__call__(normalized)
        if spans:
            batch[self._SPAN_FIELD] = spans
        return batch
