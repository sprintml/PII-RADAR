"""Exact vocabulary reductions without materializing selected decoder rows.

Imported lazily for CUDA shape search; CPU installations do not require Triton.
Each program reads one vocabulary tile directly from the decoder logits. A
second reduction combines tile winners with deterministic lowest-ID tie breaks.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _shape_tiles(
    logits, batches, positions, requested_groups, vocabulary_groups,
    valid_scores, valid_ids, outside_scores, outside_ids, finite,
    stride_batch: tl.constexpr, stride_position: tl.constexpr,
    stride_vocabulary: tl.constexpr, vocabulary_size: tl.constexpr,
    group_count: tl.constexpr, tiles: tl.constexpr, BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    tile = tl.program_id(1)
    batch = tl.load(batches + slot)
    position = tl.load(positions + slot)
    requested = tl.load(requested_groups + slot)
    token = tile * BLOCK + tl.arange(0, BLOCK)
    present = token < vocabulary_size
    group = tl.load(vocabulary_groups + token, token < group_count, other=-1)
    value = tl.load(
        logits + batch * stride_batch + position * stride_position
        + token * stride_vocabulary,
        present, other=-float("inf"),
    ).to(tl.float32)
    permitted = present & (group == requested)
    forbidden = present & (group != requested)
    best_valid = tl.max(tl.where(permitted, value, -float("inf")), 0)
    best_outside = tl.max(tl.where(forbidden, value, -float("inf")), 0)
    first_valid = tl.min(
        tl.where(permitted & (value == best_valid), token, vocabulary_size), 0,
    )
    first_outside = tl.min(
        tl.where(forbidden & (value == best_outside), token, vocabulary_size), 0,
    )
    all_finite = tl.sum(
        (present & ((value != value) | (tl.abs(value) == float("inf")))).to(tl.int32), 0,
    ) == 0
    output = slot * tiles + tile
    tl.store(valid_scores + output, best_valid)
    tl.store(valid_ids + output, first_valid)
    tl.store(outside_scores + output, best_outside)
    tl.store(outside_ids + output, first_outside)
    tl.store(finite + output, all_finite)


@triton.jit
def _combine_shape_tiles(
    valid_scores, tile_valid_ids, outside_scores, tile_outside_ids, tile_finite,
    valid_ids, outside_ids, global_ids, drops, finite,
    vocabulary_size: tl.constexpr, tiles: tl.constexpr, BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    output = slot * tiles + tile
    valid_score = tl.load(valid_scores + output, tile < tiles, other=-float("inf"))
    outside_score = tl.load(outside_scores + output, tile < tiles, other=-float("inf"))
    valid_id = tl.load(tile_valid_ids + output, tile < tiles, other=vocabulary_size)
    outside_id = tl.load(tile_outside_ids + output, tile < tiles, other=vocabulary_size)
    best_valid = tl.max(valid_score, 0)
    best_outside = tl.max(outside_score, 0)
    first_valid = tl.min(tl.where(valid_score == best_valid, valid_id, vocabulary_size), 0)
    first_outside = tl.min(
        tl.where(outside_score == best_outside, outside_id, vocabulary_size), 0,
    )
    valid_wins = (best_valid > best_outside) | (
        (best_valid == best_outside) & (first_valid < first_outside)
    )
    tl.store(valid_ids + slot, first_valid)
    tl.store(outside_ids + slot, first_outside)
    tl.store(global_ids + slot, tl.where(valid_wins, first_valid, first_outside))
    tl.store(drops + slot, tl.maximum(best_valid, best_outside) - best_outside)
    all_finite = tl.min(tl.load(tile_finite + output, tile < tiles, other=1).to(tl.int32), 0)
    tl.store(finite + slot, all_finite)


def shape_slot_winners(logits, batches, positions, requested_groups, vocabulary_groups):
    """Return exact valid/outside/global winners, score drops, and finite flags."""
    count = batches.numel()
    block = 4096
    tiles = triton.cdiv(logits.shape[-1], block)
    scratch_shape = (count, tiles)
    valid_scores = torch.empty(scratch_shape, device=logits.device, dtype=torch.float32)
    outside_scores = torch.empty_like(valid_scores)
    tile_valid_ids = torch.empty(scratch_shape, device=logits.device, dtype=torch.int32)
    tile_outside_ids = torch.empty_like(tile_valid_ids)
    tile_finite = torch.empty(scratch_shape, device=logits.device, dtype=torch.bool)
    valid_ids = torch.empty(count, device=logits.device, dtype=torch.long)
    outside_ids = torch.empty_like(valid_ids)
    global_ids = torch.empty_like(valid_ids)
    drops = torch.empty(count, device=logits.device, dtype=torch.float32)
    finite = torch.empty(count, device=logits.device, dtype=torch.bool)
    with torch.cuda.device(logits.device):
        _shape_tiles[(count, tiles)](
            logits, batches, positions, requested_groups, vocabulary_groups,
            valid_scores, tile_valid_ids, outside_scores, tile_outside_ids, tile_finite,
            *logits.stride(), logits.shape[-1], vocabulary_groups.numel(), tiles, block,
            num_warps=4,
        )
        _combine_shape_tiles[(count,)](
            valid_scores, tile_valid_ids, outside_scores, tile_outside_ids, tile_finite,
            valid_ids, outside_ids, global_ids, drops, finite,
            logits.shape[-1], tiles, triton.next_power_of_2(tiles), num_warps=4,
        )
    return valid_ids, outside_ids, global_ids, drops, finite.all()
