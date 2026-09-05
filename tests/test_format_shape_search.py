"""Exactness and bounded-batch contracts for shape candidate search."""

from itertools import product

import pytest
import torch

from src.edit_regen.format_verification.catalog import TokenAlternatives
from src.edit_regen.format_verification.shape_search import best_batched_shape_paths


class _Catalog:
    def ids_on(self, alternatives, device):
        return torch.tensor(alternatives.ids, dtype=torch.long, device=device)


def _domain(*ids):
    return TokenAlternatives(tuple(ids), tuple(str(index) for index in ids))


def _exhaustive_score(rows, domains, valid):
    candidates = (
        path for path in product(range(rows.shape[-1]), repeat=len(domains))
        if all(token in domain.ids for token, domain in zip(path, domains)) == valid
    )
    return max(
        (sum(rows[position, token] for position, token in enumerate(path))
         for path in candidates),
        default=None,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_batched_fields_match_exhaustive_shape_optima(dtype):
    generator = torch.Generator().manual_seed(817)
    logits = torch.randn((3, 7, 5), generator=generator, dtype=dtype, requires_grad=True)
    batches = torch.tensor([0, 0, 1, 1, 1, 2])
    positions = torch.tensor([4, 6, 1, 2, 5, 0])
    instances = torch.tensor([0, 0, 1, 1, 1, 2])
    domains = [_domain(0, 2), _domain(1, 3), _domain(1, 3),
               _domain(0, 2), _domain(4), _domain(0, 1, 2, 3, 4)]

    positive, negative, exists = best_batched_shape_paths(
        logits, batches, positions, domains, instances, 3, _Catalog(),
    )

    assert exists.tolist() == [True, True, False]
    assert not positive.requires_grad and not negative.requires_grad
    working = logits.detach().double() if dtype == torch.float64 else logits.detach().float()
    for instance in range(3):
        selected = (instances == instance).nonzero().flatten()
        rows = working[batches[selected], positions[selected]]
        local_domains = [domains[index] for index in selected]
        p = positive[selected]
        expected = _exhaustive_score(rows, local_domains, True)
        torch.testing.assert_close(rows.gather(1, p[:, None]).sum(), expected)
        assert all(token.item() in domain.ids for token, domain in zip(p, local_domains))
        if exists[instance]:
            n = negative[selected]
            expected = _exhaustive_score(rows, local_domains, False)
            torch.testing.assert_close(rows.gather(1, n[:, None]).sum(), expected)
            assert any(token.item() not in domain.ids for token, domain in zip(n, local_domains))


def test_shared_domains_cross_chunks_and_choose_first_tied_slot_per_instance():
    logits = torch.zeros(2, 40, 4)
    batches = torch.repeat_interleave(torch.arange(2), 40)
    positions = torch.arange(40).repeat(2)
    instances = torch.repeat_interleave(torch.arange(4), 20)
    domains = [_domain(0, 2)] * 80

    positive, negative, exists = best_batched_shape_paths(
        logits, batches, positions, domains, instances, 4, _Catalog(),
    )

    assert positive.tolist() == [0] * 80
    expected = torch.zeros(80, dtype=torch.long)
    expected[torch.tensor([0, 20, 40, 60])] = 1
    torch.testing.assert_close(negative, expected)
    assert exists.tolist() == [True] * 4


def test_float64_candidate_differences_are_preserved():
    logits = torch.tensor([[[1.0, 1.0 + 1e-9, 2.0]]], dtype=torch.float64)
    positive, negative, exists = best_batched_shape_paths(
        logits, torch.tensor([0]), torch.tensor([0]), [_domain(0, 1)],
        torch.tensor([0]), 1, _Catalog(),
    )
    assert positive.tolist() == [1]
    assert negative.tolist() == [2]
    assert exists.tolist() == [True]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_selected_logits_raise(value):
    logits = torch.zeros(1, 2, 3)
    logits[0, 1, 2] = value
    with pytest.raises(FloatingPointError, match="Non-finite"):
        best_batched_shape_paths(
            logits, torch.tensor([0]), torch.tensor([1]), [_domain(0, 1)],
            torch.tensor([0]), 1, _Catalog(),
        )


def test_empty_batch_and_absent_instance_have_no_invalid_paths():
    empty = torch.empty(0, dtype=torch.long)
    positive, negative, exists = best_batched_shape_paths(
        torch.zeros(1, 2, 3), empty, empty, [], empty, 2, _Catalog(),
    )
    assert positive.numel() == negative.numel() == 0
    assert exists.tolist() == [False, False]


@pytest.mark.parametrize("coordinate", ["batches", "positions", "instance_ids"])
def test_out_of_range_coordinates_raise(coordinate):
    args = dict(batches=torch.tensor([0]), positions=torch.tensor([0]),
                instance_ids=torch.tensor([0]))
    args[coordinate] = torch.tensor([-1])
    with pytest.raises(ValueError, match="coordinates"):
        best_batched_shape_paths(
            torch.zeros(1, 1, 3), domains=[_domain(0)],
            num_instances=1, catalog=_Catalog(), **args,
        )
