"""Reduce one evaluation batch to per-record artifact rows.

Every counter here is the ``dim=1`` form of the expression that
:meth:`CopyEditMetrics.update` and :meth:`PIITypeMetrics.update` reduce over the
whole batch. That is deliberate and load-bearing: it makes the artifact's
column sums identical to the metrics JSON's totals by construction, which is
what :class:`RecordReconciler` then verifies before any shard is promoted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch


def record_identifiers(
    batch: Mapping[str, Any],
    *,
    offset: int,
    rows: int,
) -> tuple[list[int], list[str]]:
    """Return ``(global_row, record_id)`` for one batch.

    The evaluation loader is built with ``shuffle=False``, so batch order is
    dataset order and global rows are a running counter. Identity comes from
    ``other_fields``: ``record_id`` for the external PII datasets, ``user_id``
    for the synthetic generators, and the global row when neither is present.
    """
    global_rows = list(range(offset, offset + rows))
    other_fields = batch.get("other_fields")
    values: Sequence[Any] | None = None
    if isinstance(other_fields, Mapping):
        for key in ("record_id", "user_id"):
            candidate = other_fields.get(key)
            if (
                isinstance(candidate, Sequence)
                and not isinstance(candidate, (str, bytes))
                and len(candidate) == rows
            ):
                values = candidate
                break
    if values is None:
        return global_rows, [str(row) for row in global_rows]
    return global_rows, [str(value) for value in values]


def per_record_rows(
    *,
    route: str,
    global_rows: Sequence[int],
    record_ids: Sequence[str],
    predicted_copy: torch.Tensor,
    copy_mask: torch.Tensor,
    edit_mask: torch.Tensor,
    pii_type_masks: Mapping[str, torch.Tensor],
    replacement_correct: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    """Reduce one batch to one artifact row per record."""
    if len(global_rows) != len(record_ids):
        raise ValueError("global_rows and record_ids must have matching lengths")
    if predicted_copy.shape != copy_mask.shape or copy_mask.shape != edit_mask.shape:
        raise ValueError("Prediction and target masks must have matching shapes.")
    if predicted_copy.shape[0] != len(global_rows):
        raise ValueError("Mask batch size must match the supplied record count")

    predicted_edit = ~predicted_copy
    valid = copy_mask | edit_mask
    counters = {
        "valid_tokens": valid.sum(dim=1),
        "true_positives": (predicted_edit & edit_mask).sum(dim=1),
        "true_negatives": (predicted_copy & copy_mask).sum(dim=1),
        "false_positives": (predicted_edit & copy_mask).sum(dim=1),
        "false_negatives": (predicted_copy & edit_mask).sum(dim=1),
    }
    if replacement_correct is not None:
        if replacement_correct.shape != edit_mask.shape:
            raise ValueError(
                "Replacement correctness and target masks must have matching shapes."
            )
        counters.update(
            {
                "replacement_correct": (replacement_correct & edit_mask).sum(dim=1),
                # Not derivable from the JSON: it separates a genuinely correct
                # replacement from a false-negative copy that happens to equal a
                # same-value target.
                "replacement_correct_on_predicted_edit": (
                    replacement_correct & edit_mask & predicted_edit
                ).sum(dim=1),
                "story_correct": replacement_correct.sum(dim=1),
                "story_exact_match": (replacement_correct | ~valid).all(dim=1),
            }
        )

    type_names = sorted(pii_type_masks)
    type_counters: dict[str, list[list[int]]] = {}
    if type_names:
        stacked = {
            # ``PIITypeMetrics.update`` masks by ``type_mask`` alone, not by
            # ``type_mask & edit_mask``. Mirror it literally.
            "true_positives": torch.stack(
                [(predicted_edit & pii_type_masks[name]).sum(dim=1) for name in type_names]
            ),
            "false_negatives": torch.stack(
                [(predicted_copy & pii_type_masks[name]).sum(dim=1) for name in type_names]
            ),
            "present": torch.stack(
                [pii_type_masks[name].any(dim=1) for name in type_names]
            ),
        }
        if replacement_correct is not None:
            stacked["replacement_correct"] = torch.stack(
                [
                    (replacement_correct & pii_type_masks[name]).sum(dim=1)
                    for name in type_names
                ]
            )
            stacked["replacement_correct_on_predicted_edit"] = torch.stack(
                [
                    (
                        replacement_correct & pii_type_masks[name] & predicted_edit
                    ).sum(dim=1)
                    for name in type_names
                ]
            )
        # One device sync per batch rather than one per type.
        type_counters = {
            key: value.cpu().tolist() for key, value in stacked.items()
        }

    scalars = {key: value.cpu().tolist() for key, value in counters.items()}
    conditioned = replacement_correct is not None

    rows: list[dict[str, Any]] = []
    for index, (global_row, record_id) in enumerate(zip(global_rows, record_ids)):
        types: list[dict[str, Any]] = []
        for type_index, pii_type in enumerate(type_names):
            if not type_counters["present"][type_index][index]:
                continue
            entry = {
                "pii_type": pii_type,
                "true_positives": int(
                    type_counters["true_positives"][type_index][index]
                ),
                "false_negatives": int(
                    type_counters["false_negatives"][type_index][index]
                ),
                "replacement_correct": None,
                "replacement_correct_on_predicted_edit": None,
            }
            if conditioned:
                entry["replacement_correct"] = int(
                    type_counters["replacement_correct"][type_index][index]
                )
                entry["replacement_correct_on_predicted_edit"] = int(
                    type_counters["replacement_correct_on_predicted_edit"][type_index][
                        index
                    ]
                )
            types.append(entry)
        rows.append(
            {
                "global_row": int(global_row),
                "record_id": str(record_id),
                "route": str(route),
                "valid_tokens": int(scalars["valid_tokens"][index]),
                "true_positives": int(scalars["true_positives"][index]),
                "true_negatives": int(scalars["true_negatives"][index]),
                "false_positives": int(scalars["false_positives"][index]),
                "false_negatives": int(scalars["false_negatives"][index]),
                "replacement_correct": (
                    int(scalars["replacement_correct"][index]) if conditioned else None
                ),
                "replacement_correct_on_predicted_edit": (
                    int(scalars["replacement_correct_on_predicted_edit"][index])
                    if conditioned
                    else None
                ),
                "story_correct": (
                    int(scalars["story_correct"][index]) if conditioned else None
                ),
                "story_exact_match": (
                    bool(scalars["story_exact_match"][index]) if conditioned else None
                ),
                "pii_types": types,
            }
        )
    return rows


__all__ = ["per_record_rows", "record_identifiers"]
