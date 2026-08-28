"""Training samplers that understand project dataset metadata."""

from __future__ import annotations

from torch.utils.data import ConcatDataset, Dataset
from transformers.trainer_pt_utils import LengthGroupedSampler
from transformers.trainer_utils import has_length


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


class PrecomputedLengthGroupedSamplerMixin:
    """Use precomputed dataset lengths for HF's grouped training strategy."""

    def _get_train_sampler(self, train_dataset=None):
        if train_dataset is None:
            train_dataset = self.train_dataset

        if (
            train_dataset is None
            or not has_length(train_dataset)
            or self.args.train_sampling_strategy != "group_by_length"
        ):
            return super()._get_train_sampler(train_dataset)

        model_input_name = (
            self.processing_class.model_input_names[0]
            if self.processing_class is not None
            else None
        )
        return PrecomputedLengthGroupedSampler(
            self.args.train_batch_size * self.args.gradient_accumulation_steps,
            dataset=train_dataset,
            model_input_name=model_input_name,
        )
