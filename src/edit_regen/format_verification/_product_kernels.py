"""Direct ragged-domain gathers and reductions for product semantic rules."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _product_tiles(
    logits, metadata, valid_scores, valid_indices, invalid_scores, invalid_indices, finite,
    slot_count, tiles,
    stride_batch, stride_position, stride_vocabulary,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    tile = tl.program_id(1)
    length = tl.load(metadata + 4 * slot_count + slot)
    output = slot * tiles + tile
    if tile * BLOCK < length:
        row = tl.load(metadata + slot)
        position = tl.load(metadata + slot_count + slot)
        ids = tl.load(metadata + 2 * slot_count + slot).to(tl.pointer_type(tl.int64))
        mask = tl.load(metadata + 3 * slot_count + slot).to(tl.pointer_type(tl.int8))
        alternative = tile * BLOCK + tl.arange(0, BLOCK)
        present = alternative < length
        token = tl.load(ids + alternative, present, other=0)
        permitted = tl.load(mask + alternative, present, other=0) != 0
        value = tl.load(
            logits + row * stride_batch + position * stride_position + token * stride_vocabulary,
            present, other=0,
        ).to(tl.float32)
        valid_value = tl.max(tl.where(present & permitted, value, -float("inf")), 0)
        invalid_value = tl.max(tl.where(present & ~permitted, value, -float("inf")), 0)
        first_valid = tl.min(tl.where(present & permitted & (value == valid_value), alternative, length), 0)
        first_invalid = tl.min(tl.where(present & ~permitted & (value == invalid_value), alternative, length), 0)
        is_finite = tl.sum((present & ((value != value) | (tl.abs(value) == float("inf")))).to(tl.int32), 0) == 0
        tl.store(valid_scores + output, valid_value)
        tl.store(invalid_scores + output, invalid_value)
        tl.store(valid_indices + output, first_valid)
        tl.store(invalid_indices + output, first_invalid)
        tl.store(finite + output, is_finite)
    else:
        tl.store(valid_scores + output, -float("inf"))
        tl.store(invalid_scores + output, -float("inf"))
        tl.store(valid_indices + output, length)
        tl.store(invalid_indices + output, length)
        tl.store(finite + output, 1)


@triton.jit
def _product_requests(
    metadata, offsets, valid_scores, valid_indices, invalid_scores, invalid_indices,
    tile_finite, positive, negative, exists, finite,
    slot_count, tiles,
    SLOT_BLOCK: tl.constexpr, TILE_BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    start = tl.load(offsets + request)
    stop = tl.load(offsets + request + 1)
    slot = start + tl.arange(0, SLOT_BLOCK)
    present = slot < stop
    tile = tl.arange(0, TILE_BLOCK)
    index = slot[:, None] * tiles + tile[None, :]
    inside = present[:, None] & (tile[None, :] < tiles)
    length = tl.load(metadata + 4 * slot_count + slot, present, other=1)
    valid_value = tl.load(valid_scores + index, inside, other=-float("inf"))
    invalid_value = tl.load(invalid_scores + index, inside, other=-float("inf"))
    valid_index = tl.load(valid_indices + index, inside, other=2147483647)
    invalid_index = tl.load(invalid_indices + index, inside, other=2147483647)
    best_valid = tl.max(valid_value, 1)
    best_invalid = tl.max(invalid_value, 1)
    first_valid = tl.min(tl.where(valid_value == best_valid[:, None], valid_index, 2147483647), 1)
    first_invalid = tl.min(tl.where(invalid_value == best_invalid[:, None], invalid_index, 2147483647), 1)
    delta = tl.where(present, best_invalid - best_valid, -float("inf"))
    maximum = tl.max(delta, 0)
    first_slot = tl.min(tl.where(present & (delta == maximum), slot, slot_count), 0)
    choose_invalid = (delta > 0) | (slot == first_slot)
    maximum_finite = (maximum == maximum) & (tl.abs(maximum) != float("inf"))
    negative_index = tl.where(choose_invalid & maximum_finite, first_invalid, first_valid)
    pointers = tl.load(metadata + 2 * slot_count + slot, present, other=0).to(tl.pointer_type(tl.int64))
    positive_token = tl.load(pointers + first_valid, present & (first_valid < length), other=0)
    negative_token = tl.load(pointers + negative_index, present & (negative_index < length), other=0)
    tl.store(positive + slot, positive_token, present)
    tl.store(negative + slot, negative_token, present)
    negative_score = tl.sum(tl.where(present, tl.where(choose_invalid, best_invalid, best_valid), 0), 0)
    has_invalid = (negative_score == negative_score) & (tl.abs(negative_score) != float("inf"))
    tl.store(exists + request, has_invalid)
    finite_tiles = tl.load(tile_finite + index, inside, other=1).to(tl.int32)
    tl.store(finite + request, tl.min(tl.min(finite_tiles, 1), 0))


def product_winners(logits, metadata, offsets, maximum_length):
    slots = metadata.shape[1]
    # Domain lengths are available in the host-owned cache; the caller passes
    # their maximum to avoid reading this GPU metadata back to the host.
    block = 2048
    tiles = triton.cdiv(maximum_length, block)
    shape = (slots, tiles)
    valid_scores = torch.empty(shape, device=logits.device, dtype=torch.float32)
    invalid_scores = torch.empty_like(valid_scores)
    valid_indices = torch.empty(shape, device=logits.device, dtype=torch.int32)
    invalid_indices = torch.empty_like(valid_indices)
    tile_finite = torch.empty(shape, device=logits.device, dtype=torch.bool)
    positive = torch.empty(slots, device=logits.device, dtype=torch.long)
    negative = torch.empty_like(positive)
    exists = torch.empty(len(offsets) - 1, device=logits.device, dtype=torch.bool)
    finite = torch.empty_like(exists)
    device_offsets = torch.tensor(offsets, device=logits.device, dtype=torch.long)
    max_slots = max(stop - start for start, stop in zip(offsets[:-1], offsets[1:], strict=True))
    with torch.cuda.device(logits.device):
        _product_tiles[(slots, tiles)](
            logits, metadata, valid_scores, valid_indices, invalid_scores, invalid_indices, tile_finite,
            slots, tiles, *logits.stride(), block, num_warps=4,
        )
        _product_requests[(len(offsets) - 1,)](
            metadata, device_offsets, valid_scores, valid_indices, invalid_scores, invalid_indices,
            tile_finite, positive, negative, exists, finite,
            slots, tiles, triton.next_power_of_2(max_slots), triton.next_power_of_2(tiles),
            num_warps=4,
        )
    return positive, negative, exists, finite.all()
