"""Text-only data collation for Edit ReGen."""

import math
import random
from typing import Any, Dict, List, Mapping, Sequence

import torch
from transformers import DataCollatorForLanguageModeling

from .pii_positions import PII_KEYS
from .contracts import (
    PROFILE_KEYS,
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
    validate_profile_keys,
)


_PII_TO_REPLACEMENT_FIELD_ID = {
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
    # Aligned replacement supervision maps each story position to a field, for
    # the optional field-balanced loss. A variable-length objective supervises
    # output slots instead, so its subclass turns this off.
    _derive_replacement_field_ids = True

    def __init__(self, *args, encoder_tokenizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        if encoder_tokenizer is None or encoder_tokenizer.pad_token_id is None:
            raise ValueError("Conditioned ReGen requires an encoder tokenizer with PAD")
        self.encoder_tokenizer = encoder_tokenizer

    def _replacement_field_ids(
        self,
        features: Sequence[Mapping[str, Any]],
        story_width: int,
    ) -> list[list[int]]:
        """Pad per-story PII positions into field IDs for balanced loss."""
        padded_rows = []
        for row, feature in enumerate(features):
            input_ids = list(feature["input_ids"])
            if len(input_ids) > story_width:
                raise ValueError(
                    f"Story row {row} exceeds the padded story width"
                )
            positions_by_key = feature.get("pii_positions")
            if not isinstance(positions_by_key, Mapping):
                raise ValueError(
                    "Field-balanced replacement loss requires pii_positions "
                    "for every conditioned story"
                )
            offset = (
                story_width - len(input_ids)
                if self.tokenizer.padding_side == "left"
                else 0
            )
            field_ids = [-1] * story_width
            for pii_key in PII_KEYS:
                field_id = _PII_TO_REPLACEMENT_FIELD_ID[pii_key]
                for raw_position in positions_by_key.get(pii_key, ()):
                    position = int(raw_position)
                    if position < 0 or position >= len(input_ids):
                        raise ValueError(
                            f"PII token position {position} is outside story row {row}"
                        )
                    padded_position = offset + position
                    previous = field_ids[padded_position]
                    if previous not in {-1, field_id}:
                        raise ValueError(
                            "A replacement token belongs to multiple fields"
                        )
                    field_ids[padded_position] = field_id
            padded_rows.append(field_ids)
        return padded_rows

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
        if self._derive_replacement_field_ids and all(
            "pii_positions" in feature for feature in features
        ):
            batch.setdefault("other_fields", {})[
                "replacement_field_ids"
            ] = self._replacement_field_ids(
                features,
                batch["labels"].shape[1],
            )
        return batch


class ReplacementRegenDataCollator(ProfileConditionedRegenDataCollator):
    """Collate stories whose replacement targets are separate from the labels.

    ``edit_spans`` is ragged — one variable-length target sequence per detected
    entity — so it stays a plain Python list beside the padded tensors, and it
    is a *model* input: the second canvas pass consumes it directly.
    """

    _derive_replacement_field_ids = False
    _SPAN_FIELD = "edit_spans"

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        spans = []
        without_spans = []
        for row, feature in enumerate(features):
            if not isinstance(feature, Mapping):
                raise TypeError("Replacement ReGen features must be mappings")
            try:
                row_spans = feature[self._SPAN_FIELD]
            except KeyError as error:
                raise ValueError(
                    f"Replacement row {row} is missing {self._SPAN_FIELD}"
                ) from error
            spans.append(list(row_spans))
            without_spans.append(
                {
                    key: value
                    for key, value in feature.items()
                    if key != self._SPAN_FIELD
                }
            )
        batch = super().__call__(without_spans)
        batch[self._SPAN_FIELD] = spans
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


class SampledCanvasProfileTextDocumentDataCollator(
    ProfileTextDocumentDataCollator
):
    """Collate profile reconstruction with a sampled shared canvas width.

    For a batch whose longest profile has length ``M_B``, the canvas is either
    ``canvas_max_length`` or a randomly enlarged, hardware-friendly multiple of
    ``M_B``. Every canvas position is supervised: each target sequence holds the
    profile tokens, their terminal EOS, and then PAD for the remaining width.
    """

    def __init__(
        self,
        *args,
        canvas_max_length: int,
        canvas_padding_multiple: int = 8,
        full_canvas_probability: float = 0.15,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if (
            isinstance(canvas_max_length, bool)
            or not isinstance(canvas_max_length, int)
            or canvas_max_length <= 0
        ):
            raise ValueError("canvas_max_length must be a positive integer")
        if canvas_padding_multiple not in {8, 16}:
            raise ValueError("canvas_padding_multiple must be either 8 or 16")
        if not math.isfinite(float(full_canvas_probability)) or not (
            0.1 <= float(full_canvas_probability) <= 0.2
        ):
            raise ValueError(
                "full_canvas_probability must be between 0.1 and 0.2"
            )
        self.canvas_max_length = canvas_max_length
        self.canvas_padding_multiple = canvas_padding_multiple
        self.full_canvas_probability = float(full_canvas_probability)

    @staticmethod
    def _random() -> float:
        return random.random()

    def _sample_canvas_length(self, batch_max_length: int) -> int:
        if batch_max_length > self.canvas_max_length:
            raise ValueError(
                "Batch profile length exceeds canvas_max_length: "
                f"{batch_max_length} > {self.canvas_max_length}"
            )
        if self._random() < self.full_canvas_probability:
            return self.canvas_max_length

        growth = 0.2 * self._random()
        enlarged = max(
            batch_max_length + 1,
            math.ceil(batch_max_length * (1.0 + growth)),
        )
        multiple = self.canvas_padding_multiple
        rounded = ((enlarged + multiple - 1) // multiple) * multiple
        return min(self.canvas_max_length, rounded)

    @staticmethod
    def _pack_to_canvas(
        values: torch.Tensor,
        valid_mask: torch.Tensor,
        canvas_length: int,
        *,
        fill_value: int,
    ) -> torch.Tensor:
        canvas = values.new_full(
            (values.shape[0], canvas_length),
            fill_value,
        )
        for row in range(values.shape[0]):
            packed = values[row, valid_mask[row]]
            canvas[row, : packed.numel()] = packed
        return canvas

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        batch = super().__call__(features)
        source_attention = batch["attention_mask"].to(dtype=torch.bool)
        batch_max_length = int(batch["input_ids"].shape[1])
        canvas_length = self._sample_canvas_length(batch_max_length)

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("Sampled canvas collation requires a PAD token")
        batch["input_ids"] = self._pack_to_canvas(
            batch["input_ids"],
            source_attention,
            canvas_length,
            fill_value=int(pad_token_id),
        )
        # Targets cover the whole canvas: profile tokens, the terminal EOS, and
        # then PAD. Closing the profile and holding PAD are both learned, so no
        # canvas position is ignored.
        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id is not None:
            terminal = batch["input_ids"][
                torch.arange(source_attention.shape[0]),
                source_attention.sum(dim=1) - 1,
            ]
            if not bool(terminal.eq(int(eos_token_id)).all()):
                raise ValueError(
                    "Sampled canvas collation requires every profile to end "
                    "with its terminal EOS"
                )
        batch["labels"] = batch["input_ids"].clone()
        batch["profile_token_roles"] = self._pack_to_canvas(
            batch["profile_token_roles"],
            source_attention,
            canvas_length,
            fill_value=PROFILE_TOKEN_ROLE_OTHER,
        )
        batch["profile_field_ids"] = self._pack_to_canvas(
            batch["profile_field_ids"],
            source_attention,
            canvas_length,
            fill_value=PROFILE_NO_FIELD_ID,
        )
        batch["attention_mask"] = torch.ones(
            (source_attention.shape[0], canvas_length),
            dtype=batch["attention_mask"].dtype,
            device=batch["attention_mask"].device,
        )
        return batch


class VAEProfileDDIMDataCollator:
    """Pad only ModernBERT inputs and derive layout conditioning in-cache."""

    def __init__(self, *, encoder_tokenizer, profile_keys=PROFILE_KEYS, **kwargs):
        del kwargs
        if encoder_tokenizer is None or encoder_tokenizer.pad_token_id is None:
            raise ValueError("Profile DDIM requires a ModernBERT tokenizer with PAD")
        if encoder_tokenizer.padding_side != "right":
            raise ValueError("Profile DDIM requires right-padded ModernBERT inputs")
        # The layout vector is one count per field of the *configured* corpus,
        # so a 10M-pool run conditions on 21 fields where Privasis has 20.
        self.profile_keys = validate_profile_keys(profile_keys)
        self.encoder_tokenizer = encoder_tokenizer
        # Trainer uses the processing class for serialization; this collator
        # intentionally has no Qwen tokenizer and never pads Qwen IDs.
        self.tokenizer = encoder_tokenizer

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty profile-DDIM batch")
        encoder_rows: list[list[int]] = []
        encoder_masks: list[list[int]] = []
        layout_rows: list[list[int]] = []
        total_lengths: list[int] = []
        source_indices: list[int] = []
        for row, feature in enumerate(features):
            if not isinstance(feature, Mapping):
                raise TypeError("Profile-DDIM features must be mappings")
            try:
                encoder_ids = list(feature["encoder_input_ids"])
                qwen_ids = list(feature["input_ids"])
                roles = list(feature["profile_token_roles"])
                field_ids = list(feature["profile_field_ids"])
                source_index = int(feature["source_index"])
            except KeyError as error:
                raise ValueError(
                    f"Profile-DDIM feature is missing {error.args[0]!r}"
                ) from error
            encoder_mask = list(
                feature.get("encoder_attention_mask", [1] * len(encoder_ids))
            )
            if not encoder_ids or len(encoder_ids) != len(encoder_mask):
                raise ValueError("Encoder IDs and masks must be non-empty and aligned")
            if not qwen_ids or not (
                len(qwen_ids) == len(roles) == len(field_ids)
            ):
                raise ValueError("Qwen IDs and cached annotations must be aligned")
            counts = [0] * len(self.profile_keys)
            for role, field_id in zip(roles, field_ids, strict=True):
                if int(role) != PROFILE_TOKEN_ROLE_VALUE:
                    continue
                field_id = int(field_id)
                if not 0 <= field_id < len(self.profile_keys):
                    raise ValueError(
                        f"Value token in row {row} has invalid field ID {field_id}"
                    )
                counts[field_id] += 1
            if source_index < 0:
                raise ValueError("source_index must be non-negative")
            encoder_rows.append(encoder_ids)
            encoder_masks.append(encoder_mask)
            layout_rows.append(counts)
            total_lengths.append(len(qwen_ids))
            source_indices.append(source_index)
        encoder_ids, encoder_attention = _pad_aligned_sequences(
            encoder_rows,
            masks=encoder_masks,
            pad_token_id=int(self.encoder_tokenizer.pad_token_id),
            padding_side="right",
        )
        return {
            "encoder_input_ids": encoder_ids,
            "encoder_attention_mask": encoder_attention,
            "layout_value_token_counts": torch.tensor(
                layout_rows, dtype=torch.long
            ),
            "qwen_total_lengths": torch.tensor(total_lengths, dtype=torch.long),
            "source_indices": torch.tensor(source_indices, dtype=torch.long),
        }
