"""Training samplers that understand project dataset metadata."""

from __future__ import annotations

from torch.utils.data import ConcatDataset, Dataset
from transformers.trainer_pt_utils import LengthGroupedSampler


def _precomputed_sequence_lengths(dataset: Dataset) -> list[int] | None:
    lengths = getattr(dataset, "sequence_lengths", None)
    if lengths is not None:
        lengths = list(lengths)
        if len(lengths) != len(dataset):
            raise ValueError(
                "Dataset sequence_lengths must contain one value per example"
            )
        return lengths

    if isinstance(dataset, ConcatDataset):
        combined = []
        for child in dataset.datasets:
            child_lengths = _precomputed_sequence_lengths(child)
            if child_lengths is None:
                return None
            combined.extend(child_lengths)
        return combined
    return None


class PrecomputedLengthGroupedSampler(LengthGroupedSampler):
    """Use dataset-provided lengths before falling back to HF inference."""

    def __init__(
        self,
        batch_size: int,
        dataset: Dataset,
        model_input_name: str | None = None,
        generator=None,
    ) -> None:
        super().__init__(
            batch_size=batch_size,
            dataset=dataset,
            lengths=_precomputed_sequence_lengths(dataset),
            model_input_name=model_input_name,
            generator=generator,
        )
