"""Training samplers that understand project dataset metadata."""

from __future__ import annotations

import torch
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


def length_balanced_indices(
    lengths: list[int], microbatch_size: int, world_size: int, generator=None
) -> list[int]:
    """Order indices so every rank's microbatch in a step costs the same.

    Accelerate gives batch ``i`` of this stream to rank ``i % world_size``, so a
    run of ``world_size * microbatch_size`` indices is exactly what one
    micro-step spreads across the world. Cutting a *globally* sorted order there
    makes each step one length band. Sorting inside a megabatch instead, which
    is what ``transformers`` does, leaves each megabatch's longest documents at
    a fixed offset, so rank zero draws them on every megabatch for the whole
    run: on the template cache that is 1.9x the mean rank's work for rank zero,
    and half the world's GPU time spent waiting in the collective.

    A step stays internally sorted, because padding a microbatch to its longest
    row is what the grouping is for, and its leading microbatch is therefore its
    most expensive. That lead is rolled along the ranks from step to step, or
    rank zero would still pay the difference on every one of them.

    Ties break on a fresh permutation, so equal-length documents batch together
    at random -- 98.8% of that corpus sits in a tie group wider than a step,
    which is most of the mixing the megabatch was there to provide. Whole steps
    are then shuffled so length does not order the run, except that the step
    holding the longest documents is kept first: a world that cannot fit them
    should fail at once rather than an hour in. The tail too short to fill a
    step stays last and holds the shortest documents, since a short run in the
    middle would shift every later batch onto a different rank.
    """
    microbatch_size, world_size = int(microbatch_size), int(world_size)
    if microbatch_size <= 0 or world_size <= 0:
        raise ValueError("microbatch_size and world_size must be positive")
    step_size = microbatch_size * world_size
    total = len(lengths)
    order = torch.randperm(total, generator=generator)
    widths = torch.tensor(lengths, dtype=torch.long)[order]
    order = order[torch.argsort(widths, descending=True, stable=True)]

    steps = total // step_size
    if steps < 2:
        return order.tolist()
    shuffled = torch.randperm(steps, generator=generator).tolist()
    longest = shuffled.index(0)
    shuffled[0], shuffled[longest] = shuffled[longest], shuffled[0]
    grid = order[: steps * step_size].view(steps, world_size, microbatch_size)
    grid = grid[shuffled]
    rank = torch.arange(world_size)
    step = torch.arange(steps)
    grid = grid[step[:, None], (rank[None, :] - step[:, None]) % world_size]
    return grid.reshape(-1).tolist() + order[steps * step_size :].tolist()


class PrecomputedLengthGroupedSampler(LengthGroupedSampler):
    """Use dataset-provided lengths, and balance a step across the world.

    ``batch_size`` is one rank's microbatch; ``world_size`` is how many ranks
    draw from the stream at once. Balance is a property of the whole step, since
    the ranks in it wait for each other at the collective.
    """

    def __init__(
        self,
        batch_size: int,
        dataset: Dataset,
        model_input_name: str | None = None,
        generator=None,
        world_size: int = 1,
    ) -> None:
        super().__init__(
            batch_size=batch_size,
            dataset=dataset,
            lengths=_precomputed_sequence_lengths(dataset),
            model_input_name=model_input_name,
            generator=generator,
        )
        self.world_size = int(world_size)

    def __iter__(self):
        return iter(
            length_balanced_indices(
                self.lengths,
                self.batch_size,
                self.world_size,
                generator=self.generator,
            )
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
        # Accumulation is deliberately not part of this: a rank's accumulated
        # microbatches come from consecutive steps, so balancing every step
        # balances the optimizer step that sums them.
        return PrecomputedLengthGroupedSampler(
            self.args.train_batch_size,
            dataset=train_dataset,
            model_input_name=model_input_name,
            world_size=self.args.world_size,
        )
