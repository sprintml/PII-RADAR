"""Exact shape competitors for every eligible field in a decoder batch."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from .catalog import TokenAlternatives, TokenShapeCatalog


_SLOT_CHUNK_SIZE = 16


def _cuda_slot_winners(logits, batches, positions, domains, catalog):
    """Use one vocabulary scan for canonical, disjoint tokenizer domains."""
    if logits.device.type != "cuda" or logits.dtype not in (
        torch.float16, torch.bfloat16, torch.float32,
    ):
        return None
    group_for = getattr(catalog, "shape_group_id", None)
    groups_on = getattr(catalog, "shape_group_ids_on", None)
    if group_for is None or groups_on is None or logits.shape[-1] < catalog.vocab_size:
        return None
    group_ids = [group_for(domain) for domain in domains]
    if any(group is None for group in group_ids):
        return None
    try:
        from ._shape_kernels import shape_slot_winners
    except ImportError:
        return None
    requested = torch.tensor(group_ids, device=logits.device, dtype=torch.int32)
    return shape_slot_winners(logits, batches, positions, requested, groups_on(logits.device))


def _torch_slot_winners(logits, batches, positions, domains, catalog):
    """Portable reference path, including FP64 and non-catalog domains."""
    groups: dict[tuple[int, ...], list[int]] = {}
    for index, domain in enumerate(domains):
        if domain.ids not in groups:
            if not domain.ids or any(token < 0 or token >= logits.shape[-1] for token in domain.ids):
                raise ValueError("Shape domains require valid, nonempty vocabulary IDs")
            groups[domain.ids] = []
        groups[domain.ids].append(index)
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    valid_ids = torch.empty(len(domains), dtype=torch.long, device=logits.device)
    outside_ids = torch.empty_like(valid_ids)
    global_ids = torch.empty_like(valid_ids)
    drops = torch.empty(len(domains), dtype=dtype, device=logits.device)
    finite = torch.ones((), dtype=torch.bool, device=logits.device)
    for slots in groups.values():
        allowed = catalog.ids_on(domains[slots[0]], logits.device)
        for start in range(0, len(slots), _SLOT_CHUNK_SIZE):
            indices = torch.tensor(
                slots[start:start + _SLOT_CHUNK_SIZE],
                dtype=torch.long, device=logits.device,
            )
            rows = logits[batches[indices], positions[indices]].to(dtype)
            finite = finite & torch.isfinite(rows).all()
            global_scores, global_ids[indices] = rows.max(-1)
            valid_ids[indices] = allowed[rows.index_select(-1, allowed).argmax(-1)]
            rows[:, allowed] = -torch.inf
            outside_scores, outside_ids[indices] = rows.max(-1)
            drops[indices] = global_scores - outside_scores
    return valid_ids, outside_ids, global_ids, drops, finite


@torch.no_grad()
def best_batched_shape_paths(
    logits: Tensor,
    batches: Tensor,
    positions: Tensor,
    domains: Sequence[TokenAlternatives],
    instance_ids: Tensor,
    num_instances: int,
    catalog: TokenShapeCatalog,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return slotwise valid/invalid IDs and which instances have a negative.

    CUDA searches stream vocabulary tiles directly from the decoder logits;
    the portable fallback groups slots by domain in bounded vocabulary chunks.
    Each field instance's strongest invalid sequence is the unconstrained best
    sequence with its cheapest forced outside-domain choice. Equal-cost choices
    use the lowest input slot index. Instances without an invalid candidate
    return their unconstrained IDs and a false ``invalid_exists`` entry.

    Search stays detached and preserves FP64 inputs. The only host scalar read
    checks finite logits and coordinate bounds after all device computations.
    """
    if logits.ndim != 3 or not logits.is_floating_point():
        raise ValueError("Shape logits must be floating point [batch, sequence, vocabulary]")
    if isinstance(num_instances, bool) or not isinstance(num_instances, int) or num_instances < 0:
        raise ValueError("num_instances must be a non-negative integer")
    count = len(domains)
    for tensor, name in (
        (batches, "batches"), (positions, "positions"),
        (instance_ids, "instance_ids"),
    ):
        if tensor.ndim != 1 or tensor.numel() != count or tensor.dtype != torch.long:
            raise ValueError(f"{name} must contain one long index per shape slot")
        if tensor.device != logits.device:
            raise ValueError(f"{name} must be on the logits device")
    if not count:
        empty = torch.empty(0, dtype=torch.long, device=logits.device)
        return empty, empty.clone(), torch.zeros(
            num_instances, dtype=torch.bool, device=logits.device,
        )
    if num_instances == 0 or min(logits.shape) == 0:
        raise ValueError("Nonempty shape slots require instances and nonempty logits")

    coordinates_valid = (
        ((batches >= 0) & (batches < logits.shape[0])).all()
        & ((positions >= 0) & (positions < logits.shape[1])).all()
        & ((instance_ids >= 0) & (instance_ids < num_instances)).all()
    )
    # Keep invalid coordinates safe until the single combined status read.
    safe_batches = batches.clamp(0, logits.shape[0] - 1)
    safe_positions = positions.clamp(0, logits.shape[1] - 1)
    safe_instances = instance_ids.clamp(0, num_instances - 1)
    winners = _cuda_slot_winners(logits, safe_batches, safe_positions, domains, catalog)
    if winners is None:
        winners = _torch_slot_winners(logits, safe_batches, safe_positions, domains, catalog)
    valid_ids, outside_ids, global_ids, drops, finite = winners

    best_drop = drops.new_full((num_instances,), torch.inf)
    best_drop.scatter_reduce_(0, safe_instances, drops, reduce="amin", include_self=True)
    invalid_exists = torch.isfinite(best_drop)
    slot_ids = torch.arange(count, device=logits.device)
    candidates = torch.where(
        (drops == best_drop[safe_instances]) & torch.isfinite(drops),
        slot_ids, count,
    )
    chosen_slots = torch.full(
        (num_instances,), count, dtype=torch.long, device=logits.device,
    )
    chosen_slots.scatter_reduce_(
        0, safe_instances, candidates, reduce="amin", include_self=True,
    )
    invalid_ids = torch.where(
        slot_ids == chosen_slots[safe_instances], outside_ids, global_ids,
    )

    status = int((~coordinates_valid).long() + 2 * (~finite).long())
    if status & 1:
        raise ValueError("Shape slot coordinates are outside the logits or instance range")
    if status & 2:
        raise FloatingPointError("Non-finite format logits")
    return valid_ids, invalid_ids, invalid_exists


__all__ = ["best_batched_shape_paths"]
