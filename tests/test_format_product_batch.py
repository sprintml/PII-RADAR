"""Exact heterogeneous product-language searches and differentiable gathers."""

from itertools import product

import pytest
import torch

from src.edit_regen.format_verification.catalog import TokenAlternatives
from src.edit_regen.format_verification.product_search import ProductBatchSearch, ProductRequest
from src.edit_regen.format_verification.search import _product_component_batched


class _Catalog:
    def __init__(self):
        self.tables = {}

    def ids_on(self, domain, device):
        key = domain.ids, device
        if key not in self.tables:
            self.tables[key] = torch.tensor(domain.ids, device=device, dtype=torch.long)
        return self.tables[key]


def _domain(*ids):
    return TokenAlternatives(tuple(ids), tuple(str(value) for value in ids))


def _reference(logits, requests):
    positions, positive, negative, exists, offsets = [], [], [], [], [0]
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    for request in requests:
        scores = tuple(logits[request.row, position, list(domain.ids)].to(dtype)[None]
                       for position, domain in zip(request.positions, request.alternatives, strict=True))
        component = _product_component_batched(scores, tuple(range(len(scores))), request.masks)
        positive.extend(domain.ids[index] for domain, index in zip(request.alternatives, component.paths[0, 0].tolist(), strict=True))
        negative.extend(domain.ids[index] for domain, index in zip(request.alternatives, component.paths[0, 1].tolist(), strict=True))
        positions.extend(request.positions)
        exists.append(bool(torch.isfinite(component.values[0, 1])))
        offsets.append(len(positive))
    return positions, positive, negative, exists, tuple(offsets)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_product_requests_match_exhaustive_optima(dtype):
    generator = torch.Generator().manual_seed(917)
    logits = torch.randn(3, 6, 5, generator=generator).to(dtype)
    domain = _domain(0, 1, 2)
    other = _domain(4, 2)
    requests = [
        ProductRequest(0, (1, 4), (domain, other), (torch.tensor([True, False, True]), torch.tensor([False, True]))),
        ProductRequest(1, (0,), (other,), (torch.tensor([True, True]),)),
        ProductRequest(2, (0, 2, 3), (other, domain, domain),
                       (torch.tensor([True, False]), torch.tensor([False, True, True]), torch.tensor([True, True, False]))),
    ]
    result = ProductBatchSearch(_Catalog()).compute(logits, requests)
    reference = _reference(logits, requests)
    assert (result.positions.tolist(), result.valid_ids.tolist(), result.invalid_ids.tolist(), result.exists.tolist(), result.offsets) == reference
    assert result.request_indices == (0, 1, 2)
    working = logits.double() if dtype == torch.float64 else logits.float()
    for index, request in enumerate(requests):
        start, stop = result.offsets[index:index + 2]
        for valid in (True, False):
            candidate_scores = []
            for alternatives in product(*(range(len(domain.ids)) for domain in request.alternatives)):
                if all(mask[choice] for mask, choice in zip(request.masks, alternatives, strict=True)) == valid:
                    candidate_scores.append(sum(working[request.row, position, domain.ids[choice]]
                                                for position, domain, choice in zip(request.positions, request.alternatives, alternatives, strict=True)))
            if candidate_scores:
                path = result.valid_ids[start:stop] if valid else result.invalid_ids[start:stop]
                actual = working[request.row, list(request.positions), path].sum()
                torch.testing.assert_close(actual, max(candidate_scores))
            else:
                assert not result.exists[index]


def _heterogeneous_requests():
    small = _domain(4097, 2, 0)  # Preserve alternative order even for custom unsorted IDs.
    large = _domain(*range(4103))
    full = _domain(4, 3)
    small_mask = torch.tensor([False, True, True])
    large_mask = torch.ones(4103, dtype=torch.bool)
    large_mask[[0, 2048, 4096, 4102]] = False
    full_mask = torch.ones(2, dtype=torch.bool)
    return [
        ProductRequest(0, (1, 5), (small, large), (small_mask, large_mask)),
        ProductRequest(1, (0, 2, 4), (large, small, full), (large_mask, small_mask, full_mask)),
        ProductRequest(2, (3,), (full,), (full_mask,)),
    ]


def _loss(logits, result, requests):
    # Mirrors caller-side differentiable scoring; search itself stays detached.
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    loss = logits[0, 0, 0].to(dtype) * 0
    for index, request in enumerate(requests):
        if result.exists[index]:
            start, stop = result.offsets[index:index + 2]
            positive = logits[request.row, result.positions[start:stop], result.valid_ids[start:stop]].to(dtype).sum()
            negative = logits[request.row, result.positions[start:stop], result.invalid_ids[start:stop]].to(dtype).sum()
            loss = loss + (100 + negative - positive).relu()
    return loss


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_cuda_product_candidates_and_gradients_match_reference(dtype, noncontiguous):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for fused product search")
    generator = torch.Generator().manual_seed(771)
    logits = torch.randint(-4, 5, (3, 6, 4111), generator=generator).to(dtype)
    if noncontiguous:
        logits = logits.transpose(1, 2).contiguous().transpose(1, 2)
    cpu = logits.detach().requires_grad_()
    cuda = logits.cuda().detach().requires_grad_()
    requests = _heterogeneous_requests()
    expected = ProductBatchSearch(_Catalog()).compute(cpu, requests)
    actual = ProductBatchSearch(_Catalog()).compute(cuda, requests)
    for name in ("positions", "valid_ids", "invalid_ids", "exists"):
        torch.testing.assert_close(getattr(actual, name).cpu(), getattr(expected, name))
    assert actual.offsets == expected.offsets
    cpu_loss, cuda_loss = _loss(cpu, expected, requests), _loss(cuda, actual, requests)
    torch.testing.assert_close(cuda_loss.cpu(), cpu_loss)
    cpu_loss.backward()
    cuda_loss.backward()
    torch.testing.assert_close(cuda.grad.cpu(), cpu.grad)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_product_equal_scores_force_first_slot_and_prefer_valid_elsewhere(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for fused product search")
    domain = _domain(3, 2, 1, 0)
    mask = torch.tensor([False, False, True, True])
    requests = [ProductRequest(0, (0, 1, 2), (domain,) * 3, (mask,) * 3)]
    result = ProductBatchSearch(_Catalog()).compute(torch.zeros(1, 3, 4, device=device), requests)
    assert result.valid_ids.tolist() == [1, 1, 1]
    assert result.invalid_ids.tolist() == [3, 1, 1]
    assert result.exists.tolist() == [True]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_product_mask_cache_invalidates_in_place_edits(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for fused product search")
    domain = _domain(0, 1)
    mask = torch.tensor([True, False])
    request = ProductRequest(0, (0,), (domain,), (mask,))
    search = ProductBatchSearch(_Catalog())
    logits = torch.tensor([[[2.0, 1.0]]], device=device)
    first = search.compute(logits, [request])
    mask.logical_not_()
    second = search.compute(logits, [request])
    assert first.valid_ids.tolist() == second.invalid_ids.tolist() == [0]
    assert first.invalid_ids.tolist() == second.valid_ids.tolist() == [1]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_product_nonfinite_domain_scores_raise(value, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for fused product search")
    domain = _domain(0, 2)
    logits = torch.zeros(1, 1, 3, device=device)
    logits[0, 0, 2] = value
    with pytest.raises(FloatingPointError, match="Non-finite"):
        ProductBatchSearch(_Catalog()).compute(logits, [ProductRequest(0, (0,), (domain,), (torch.tensor([True, False]),))])


def test_product_empty_requests_and_malformed_masks():
    search = ProductBatchSearch(_Catalog())
    logits = torch.zeros(1, 1, 3)
    empty = search.compute(logits, [])
    assert empty.offsets == (0,) and empty.request_indices == ()
    assert empty.positions.numel() == empty.exists.numel() == 0
    with pytest.raises(ValueError, match="valid alternative"):
        search.compute(logits, [ProductRequest(0, (0,), (_domain(0, 1),), (torch.tensor([False, False]),))])
    with pytest.raises(ValueError, match="CPU bool"):
        search.compute(logits, [ProductRequest(0, (0,), (_domain(0, 1),), (torch.tensor([1, 0]),))])
    with pytest.raises(ValueError, match="match"):
        search.compute(logits, [ProductRequest(0, (0,), (_domain(0, 1),), (torch.tensor([True]),))])


@pytest.mark.parametrize("bad_request", [
    ProductRequest(-1, (0,), (_domain(0),), (torch.tensor([True]),)),
    ProductRequest(0, (3,), (_domain(0),), (torch.tensor([True]),)),
    ProductRequest(0, (0,), (_domain(3),), (torch.tensor([True]),)),
])
def test_product_invalid_coordinates_raise(bad_request):
    with pytest.raises(ValueError, match="outside"):
        ProductBatchSearch(_Catalog()).compute(torch.zeros(1, 1, 3), [bad_request])
