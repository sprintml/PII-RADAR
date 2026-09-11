"""Length-grouped sampling over cached datasets and the trainers that use it."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import (
    ConcatDataset,
    Dataset,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
)

from src.edit_regen.trainer.profile_encoding import ProfileEncodingTrainer
from src.edit_regen.trainer.regen import ReGenTrainer
from src.edit_regen.trainer.sampling import (
    PrecomputedLengthGroupedSampler,
    length_balanced_indices,
)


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
        world_size=4,
    )
    trainer.processing_class = SimpleNamespace(model_input_names=["input_ids"])

    sampler = trainer._get_train_sampler(dataset)
    assert isinstance(sampler, PrecomputedLengthGroupedSampler)
    # One rank's microbatch and the width of the world it is balanced across.
    # Accumulation is not part of it.
    assert (sampler.batch_size, sampler.world_size) == (2, 4)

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
        world_size=4,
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


def _rank_costs(order, lengths, world, per_device):
    """Cost each rank sees per step, the way Accelerate shards this stream.

    ``BatchSamplerShard`` gives batch ``i`` to rank ``i % world``, and a padded
    batch costs its longest row, so this is what the ranks wait on each other for.
    """
    batches = [
        order[start : start + per_device]
        for start in range(0, len(order) - per_device + 1, per_device)
    ]
    steps = len(batches) // world
    return [
        [max(lengths[i] for i in batches[step * world + rank]) * per_device
         for rank in range(world)]
        for step in range(steps)
    ]


def test_no_rank_is_the_systematic_straggler():
    """The defect this replaces is structural, so it is measured against it.

    ``get_length_grouped_indices`` sorts inside a megabatch, so each megabatch's
    longest documents sit at a fixed offset in the stream and Accelerate hands
    that offset to the same rank every time. The other ranks then wait for it at
    every collective, for the whole run.
    """
    from transformers.trainer_pt_utils import get_length_grouped_indices

    world, per_device, accumulation = 8, 4, 4
    # A tight bulk plus a heavy tail: a rank pays for the longest row in its
    # batch however short the rest of them are.
    lengths = [400 + (i * 7919) % 1600 for i in range(32000)]
    lengths += [3000 + (i * 104729) % 12000 for i in range(768)]

    def rank_shares(order):
        costs = _rank_costs(order, lengths, world, per_device)
        totals = [sum(step[rank] for step in costs) for rank in range(world)]
        return [total / (sum(totals) / world) for total in totals]

    torch.manual_seed(0)
    upstream = rank_shares(
        get_length_grouped_indices(lengths, per_device * accumulation)
    )
    torch.manual_seed(0)
    order = length_balanced_indices(lengths, per_device, world)
    ours = rank_shares(order)

    assert sorted(order) == list(range(len(lengths)))
    # Upstream loads rank zero and unloads the last rank, monotonically.
    assert upstream[0] == max(upstream) and upstream[-1] == min(upstream)
    assert max(upstream) > 1.1, upstream
    # Ours spreads every step evenly, so no rank leads and none trails.
    assert max(ours) < 1.01, ours


def test_longest_documents_come_first_so_a_tight_fit_fails_at_once():
    world, per_device = 4, 2
    lengths = [i for i in range(800)]
    torch.manual_seed(0)
    order = length_balanced_indices(lengths, per_device, world)
    assert max(lengths[i] for i in order[: world * per_device]) == max(lengths)


def test_equal_lengths_still_batch_together_at_random():
    """Grouping must not make batch composition a function of length alone."""
    lengths = [100] * 256 + [200] * 256
    torch.manual_seed(0)
    first = length_balanced_indices(lengths, 4, 8)
    torch.manual_seed(1)
    second = length_balanced_indices(lengths, 4, 8)
    assert first != second
    for order in (first, second):
        for start in range(0, len(order), 32):
            assert len({lengths[i] for i in order[start : start + 32]}) == 1


def test_step_shape_must_be_positive():
    with pytest.raises(ValueError, match="must be positive"):
        length_balanced_indices([1, 2, 3], 0, 2)
    with pytest.raises(ValueError, match="must be positive"):
        length_balanced_indices([1, 2, 3], 2, 0)
