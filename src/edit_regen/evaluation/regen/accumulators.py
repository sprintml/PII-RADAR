"""Streaming metric containers for ReGen copy/edit evaluation.

All three live in one module because :class:`PIITypeMetrics` calls
``CopyEditMetrics._rate``: splitting them would make that a circular import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch


@dataclass
class PIITypeMetrics:
    """Edit-token metrics for one PII annotation type."""

    true_positives: int = 0
    false_negatives: int = 0
    sample_count: int = 0
    replacement_correct: int | None = None
    replacement_count: int | None = None

    @property
    def edit_count(self) -> int:
        return self.true_positives + self.false_negatives

    @property
    def tpr(self) -> float | None:
        return CopyEditMetrics._rate(self.true_positives, self.edit_count)

    @property
    def fnr(self) -> float | None:
        return CopyEditMetrics._rate(self.false_negatives, self.edit_count)

    def update(
        self,
        *,
        predicted_copy: torch.Tensor,
        type_mask: torch.Tensor,
        replacement_correct: torch.Tensor | None = None,
    ) -> None:
        """Accumulate predictions at positions belonging to this PII type."""
        if predicted_copy.shape != type_mask.shape:
            raise ValueError("Prediction and PII type masks must have matching shapes.")
        if (
            replacement_correct is not None
            and replacement_correct.shape != type_mask.shape
        ):
            raise ValueError(
                "Replacement correctness and PII type masks must have matching shapes."
            )
        self.true_positives += int((~predicted_copy & type_mask).sum().item())
        self.false_negatives += int((predicted_copy & type_mask).sum().item())
        self.sample_count += int(type_mask.any(dim=1).sum().item())
        if replacement_correct is not None:
            if self.replacement_correct is None:
                self.replacement_correct = 0
                self.replacement_count = 0
            self.replacement_correct += int(
                (replacement_correct & type_mask).sum().item()
            )
            self.replacement_count += int(type_mask.sum().item())

    def to_dict(self) -> dict[str, int | float | None]:
        result: dict[str, int | float | None] = {
            "true_positives": self.true_positives,
            "false_negatives": self.false_negatives,
            "sample_count": self.sample_count,
            "edit_count": self.edit_count,
            "tpr": self.tpr,
            "fnr": self.fnr,
        }
        if self.replacement_count is not None:
            result.update(
                {
                    "replacement_correct": self.replacement_correct,
                    "replacement_count": self.replacement_count,
                    "replacement_accuracy": CopyEditMetrics._rate(
                        int(self.replacement_correct or 0), self.replacement_count
                    ),
                }
            )
        return result


@dataclass
class CopyEditMetrics:
    """Token-level confusion counts with edit treated as the positive class."""

    true_positives: int = 0
    true_negatives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    sample_count: int = 0
    pii_type_metrics: dict[str, PIITypeMetrics] = field(default_factory=dict)

    @staticmethod
    def _rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    @property
    def edit_count(self) -> int:
        return self.true_positives + self.false_negatives

    @property
    def copy_count(self) -> int:
        return self.true_negatives + self.false_positives

    @property
    def token_count(self) -> int:
        return self.edit_count + self.copy_count

    @property
    def tpr(self) -> float | None:
        return self._rate(self.true_positives, self.edit_count)

    @property
    def fnr(self) -> float | None:
        return self._rate(self.false_negatives, self.edit_count)

    @property
    def tnr(self) -> float | None:
        return self._rate(self.true_negatives, self.copy_count)

    @property
    def fpr(self) -> float | None:
        return self._rate(self.false_positives, self.copy_count)

    def update(
        self,
        *,
        predicted_copy: torch.Tensor,
        copy_mask: torch.Tensor,
        edit_mask: torch.Tensor,
        pii_type_masks: Mapping[str, torch.Tensor] | None = None,
        replacement_correct: torch.Tensor | None = None,
    ) -> None:
        """Accumulate one batch of operation predictions and ground truth."""
        if not (predicted_copy.shape == copy_mask.shape == edit_mask.shape):
            raise ValueError("Prediction and target masks must have matching shapes.")
        self.false_negatives += int((predicted_copy & edit_mask).sum().item())
        self.true_positives += int((~predicted_copy & edit_mask).sum().item())
        self.false_positives += int((~predicted_copy & copy_mask).sum().item())
        self.true_negatives += int((predicted_copy & copy_mask).sum().item())
        self.sample_count += int(predicted_copy.shape[0])
        for pii_type, type_mask in (pii_type_masks or {}).items():
            self.pii_type_metrics.setdefault(str(pii_type), PIITypeMetrics()).update(
                predicted_copy=predicted_copy,
                type_mask=type_mask,
                replacement_correct=replacement_correct,
            )

    def to_dict(self) -> dict[str, Any]:
        """Return counts and rates in a JSON-serializable mapping."""
        return {
            "true_positives": self.true_positives,
            "true_negatives": self.true_negatives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "sample_count": self.sample_count,
            "edit_count": self.edit_count,
            "copy_count": self.copy_count,
            "token_count": self.token_count,
            "tpr": self.tpr,
            "tnr": self.tnr,
            "fpr": self.fpr,
            "fnr": self.fnr,
            "pii_type_metrics": {
                pii_type: self.pii_type_metrics[pii_type].to_dict()
                for pii_type in sorted(self.pii_type_metrics)
            },
        }


@dataclass
class ProfileConditionedMetrics:
    """Copy/edit counts plus target-replacement and reconstructed-story quality."""

    gate: CopyEditMetrics
    replacement_correct: int = 0
    replacement_count: int = 0
    story_correct: int = 0
    story_token_count: int = 0
    story_exact_match: int = 0

    def to_dict(self) -> dict[str, Any]:
        result = self.gate.to_dict()
        result.update(
            {
                "replacement_correct": self.replacement_correct,
                "replacement_count": self.replacement_count,
                "replacement_accuracy": (
                    self.replacement_correct / self.replacement_count
                    if self.replacement_count
                    else None
                ),
                "story_correct": self.story_correct,
                "story_token_count": self.story_token_count,
                "story_token_accuracy": (
                    self.story_correct / self.story_token_count
                    if self.story_token_count
                    else None
                ),
                "story_exact_match": self.story_exact_match,
                "story_exact_match_rate": (
                    self.story_exact_match / self.gate.sample_count
                    if self.gate.sample_count
                    else None
                ),
            }
        )
        return result


__all__ = [
    "CopyEditMetrics",
    "PIITypeMetrics",
    "ProfileConditionedMetrics",
]
