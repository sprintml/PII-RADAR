"""Length-grouped sampling over cached datasets and the trainers that use it."""

from types import SimpleNamespace

import pytest
from torch.utils.data import (
    ConcatDataset,
    Dataset,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
)

from src.edit_regen.trainer.profile_encoding import ProfileEncodingTrainer
from src.edit_regen.trainer.regen import ReGenTrainer
from src.edit_regen.trainer.sampling import PrecomputedLengthGroupedSampler


class _MetadataDataset(Dataset):
    def __init__(self, lengths):
        self.sequence_lengths = tuple(lengths)
        self.item_reads = 0

    def __len__(self):
        return len(self.sequence_lengths)

    def __getitem__(self, index):
        self.item_reads += 1
        return {"input_ids": [0] * self.sequence_lengths[index]}


def test_sampler_reads_concat_metadata_without_loading_examples():
    first = _MetadataDataset([7, 2])
    second = _MetadataDataset([5, 3])
    dataset = ConcatDataset([first, second])

    sampler = PrecomputedLengthGroupedSampler(batch_size=2, dataset=dataset)

    assert sampler.lengths == [7, 2, 5, 3]
    assert first.item_reads == second.item_reads == 0
    assert sorted(sampler) == list(range(len(dataset)))


def test_sampler_falls_back_to_transformers_length_inference():
    class PlainDataset(Dataset):
        examples = ([0, 1, 2], [0])

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, index):
            return {"input_ids": self.examples[index]}

    sampler = PrecomputedLengthGroupedSampler(
        batch_size=2,
        dataset=PlainDataset(),
        model_input_name="input_ids",
    )

    assert sampler.lengths == [3, 1]


@pytest.mark.parametrize("trainer_class", [ReGenTrainer, ProfileEncodingTrainer])
def test_trainers_only_replace_grouped_sampler(trainer_class):
    dataset = _MetadataDataset([4, 1])
    trainer = object.__new__(trainer_class)
    trainer.args = SimpleNamespace(
        train_sampling_strategy="group_by_length",
        train_batch_size=2,
        gradient_accumulation_steps=3,
    )
    trainer.processing_class = SimpleNamespace(model_input_names=["input_ids"])

    sampler = trainer._get_train_sampler(dataset)
    assert isinstance(sampler, PrecomputedLengthGroupedSampler)
    assert sampler.batch_size == 6

    trainer.args.train_sampling_strategy = "random"
    assert isinstance(trainer._get_train_sampler(dataset), RandomSampler)

    trainer.args.train_sampling_strategy = "sequential"
    assert isinstance(trainer._get_train_sampler(dataset), SequentialSampler)

    trainer.args.train_sampling_strategy = "unsupported"
    assert isinstance(trainer._get_train_sampler(dataset), RandomSampler)


@pytest.mark.parametrize("trainer_class", [ReGenTrainer, ProfileEncodingTrainer])
def test_trainers_resolve_omitted_dataset_for_grouped_sampler(trainer_class):
    dataset = _MetadataDataset([4, 1])
    trainer = object.__new__(trainer_class)
    trainer.train_dataset = dataset
    trainer.args = SimpleNamespace(
        train_sampling_strategy="group_by_length",
        train_batch_size=2,
        gradient_accumulation_steps=3,
    )
    trainer.processing_class = SimpleNamespace(model_input_names=["input_ids"])

    sampler = trainer._get_train_sampler()

    assert isinstance(sampler, PrecomputedLengthGroupedSampler)
    assert sampler.lengths == [4, 1]


@pytest.mark.parametrize("trainer_class", [ReGenTrainer, ProfileEncodingTrainer])
def test_trainers_delegate_unsized_grouping_to_transformers(trainer_class):
    class UnsizedDataset(IterableDataset):
        def __iter__(self):
            yield {"input_ids": [0]}

    trainer = object.__new__(trainer_class)
    trainer.args = SimpleNamespace(train_sampling_strategy="group_by_length")

    assert trainer._get_train_sampler(UnsizedDataset()) is None
