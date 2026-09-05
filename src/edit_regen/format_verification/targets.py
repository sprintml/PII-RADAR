"""Prepare immutable format annotations in CPU data-loader workers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from src.edit_regen.data.contracts import (
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
)


PackedFormatRow = tuple[
    tuple[int, ...], tuple[int, ...], tuple[int, ...], frozenset[int],
]


@dataclass(frozen=True)
class PreparedFormatTargets:
    """Packed labels and annotations, independent of model tensors and scores.

    All members are ordinary immutable Python values. In particular this object
    is neither a tensor container nor an object with ``.to()``, so Accelerate
    retains it on the host when it transfers the rest of a batch to the device.
    """

    width: int
    batch_shape: tuple[int, int]
    max_token_id: int
    field_names: tuple[str, ...]
    rows: tuple[PackedFormatRow, ...]


def prepare_format_targets(
    labels,
    profile_token_roles,
    profile_field_ids,
    attention_mask=None,
    *,
    field_names: Sequence[str],
) -> PreparedFormatTargets:
    """Validate and pack known field positions before the model forward pass.

    The collator calls this with CPU tensors. Direct loss callers may also use
    it as a fallback with device tensors; only the collator path avoids those
    device-to-host copies. The vocabulary upper bound and decoder prefix depend
    on the model output and are validated by the loss computer afterwards.
    """
    if not isinstance(labels, Tensor) or labels.ndim != 2 or labels.shape[0] == 0:
        raise ValueError("Format labels must have nonempty shape [batch, sequence]")
    roles, fields = profile_token_roles, profile_field_ids
    for value, name in (
        (roles, "profile_token_roles"), (fields, "profile_field_ids"),
    ):
        if not isinstance(value, Tensor) or value.shape != labels.shape:
            raise ValueError(f"{name} must match format labels")
    if attention_mask is None:
        attention_mask = torch.ones_like(labels, dtype=torch.bool)
    elif not isinstance(attention_mask, Tensor) or attention_mask.shape != labels.shape:
        raise ValueError("Format attention_mask must match labels")
    labels, roles, fields, attention = (
        value.detach().cpu()
        for value in (labels, roles, fields, attention_mask)
    )
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if any(value.dtype not in integer_dtypes for value in (labels, roles, fields)):
        raise ValueError("Format labels and annotations must contain integer IDs")
    if not bool(((attention == 0) | (attention == 1)).all()):
        raise ValueError("Format attention_mask must be binary")
    attention = attention.bool()
    if not bool((
        (roles == PROFILE_TOKEN_ROLE_OTHER)
        | (roles == PROFILE_TOKEN_ROLE_KEY)
        | (roles == PROFILE_TOKEN_ROLE_VALUE)
    ).all()):
        raise ValueError("profile_token_roles contains an unknown role")
    field_names = tuple(field_names)
    if not bool(((fields >= PROFILE_NO_FIELD_ID) & (fields < len(field_names))).all()):
        raise ValueError("profile_field_ids contains an unknown field ID")
    structural = roles != PROFILE_TOKEN_ROLE_OTHER
    if (
        not bool((fields[structural] >= 0).all())
        or not bool((fields[~structural] == PROFILE_NO_FIELD_ID).all())
    ):
        raise ValueError("Profile roles and field IDs are inconsistent")
    if not bool(((labels == -100) | (labels >= 0)).all()):
        raise ValueError("Format labels contain an unknown token ID")
    width = int(attention.sum(-1).max())
    if width <= 0:
        raise ValueError("Format logits require a profile prefix and target canvas")
    rows = []
    for row in range(labels.shape[0]):
        incomplete = frozenset(fields[
            row, structural[row] & (~attention[row] | labels[row].eq(-100))
        ].tolist())
        rows.append((
            tuple(labels[row, attention[row]].tolist()),
            tuple(roles[row, attention[row]].tolist()),
            tuple(fields[row, attention[row]].tolist()),
            incomplete,
        ))
    return PreparedFormatTargets(
        width=width,
        batch_shape=tuple(labels.shape),
        max_token_id=int(labels.max()),
        field_names=field_names,
        rows=tuple(rows),
    )


class FormatTargetsCollator:
    """Retain prepared annotations alongside an existing collator's outputs."""

    def __init__(self, collator, field_names: Sequence[str]):
        self.collator = collator
        self.field_names = tuple(field_names)

    def __getattr__(self, name):
        # Pickle can query attributes before restoring this instance's state.
        # Reading __dict__ directly avoids recursively looking up ``collator``.
        collator = self.__dict__.get("collator")
        if collator is None:
            raise AttributeError(name)
        return getattr(collator, name)

    def __call__(self, features):
        batch = dict(self.collator(features))
        prepared = prepare_format_targets(
            labels=batch.get("labels"),
            profile_token_roles=batch.get("profile_token_roles"),
            profile_field_ids=batch.get("profile_field_ids"),
            attention_mask=batch.get("attention_mask"),
            field_names=self.field_names,
        )
        other_fields = batch.get("other_fields", {})
        if not isinstance(other_fields, Mapping):
            raise ValueError("Format collator other_fields must be a mapping")
        batch["other_fields"] = {**other_fields, "_format_targets": prepared}
        return batch


__all__ = ["PreparedFormatTargets", "prepare_format_targets", "FormatTargetsCollator"]
