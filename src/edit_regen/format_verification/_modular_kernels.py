"""Fused exact max-sum checksum search; imported only for CUDA FP32 scores."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _checksum_paths(
    Values, Ids, Active, History, Positive, Negative, Exists,
    SLOTS: tl.constexpr, ACTIVE_COUNT: tl.constexpr,
    MODULUS: tl.constexpr, ACCEPTED: tl.constexpr,
    STATES: tl.constexpr, SLOT_BLOCK: tl.constexpr, DIGIT_TIES: tl.constexpr,
):
    row = tl.program_id(0)
    states = tl.arange(0, STATES)
    slots = tl.arange(0, SLOT_BLOCK)
    # Fixed-residue slots are independent of the checksum competition. Choose
    # the first highest-scoring alternative there, just as torch.argmax does.
    offsets = (row * SLOTS + slots[:, None]) * MODULUS + states[None, :]
    values = tl.load(Values + offsets, (slots[:, None] < SLOTS) & (states[None, :] < MODULUS), -float("inf"))
    ids = tl.load(Ids + offsets, (slots[:, None] < SLOTS) & (states[None, :] < MODULUS), 2147483647)
    maxima = tl.max(values, 1)
    base = tl.min(tl.where(values == maxima[:, None], ids, 2147483647), 1)
    tl.store(Positive + row * SLOTS + slots, base, slots < SLOTS)
    tl.store(Negative + row * SLOTS + slots, base, slots < SLOTS)

    dp = tl.where(states == 0, 0.0, -float("inf"))
    # Triton remainder keeps the numerator's sign. Padded group columns can
    # exceed MODULUS, so add two moduli to keep every gather index in bounds,
    # including columns that are subsequently masked to negative infinity.
    predecessors = (states[:, None] - states[None, :] + 2 * MODULUS) % MODULUS
    for step in range(ACTIVE_COUNT):
        slot = tl.load(Active + step)
        group_values = tl.load(Values + (row * SLOTS + slot) * MODULUS + states, states < MODULUS, -float("inf"))
        previous = tl.gather(tl.broadcast_to(dp[None, :], (STATES, STATES)), predecessors, 1)
        candidates = previous + group_values[None, :]
        next_dp = tl.max(candidates, 1)
        if DIGIT_TIES:
            alternative_ids = tl.load(Ids + (row * SLOTS + slot) * MODULUS + states, states < MODULUS, STATES)
            tie_codes = alternative_ids * STATES + states
            best_codes = tl.min(tl.where(candidates == next_dp[:, None], tie_codes[None, :], STATES * STATES), 1)
            groups = best_codes % STATES
        else:
            groups = tl.min(tl.where(candidates == next_dp[:, None], states[None, :], STATES), 1)
        dp = tl.where(states < MODULUS, next_dp, -float("inf"))
        tl.store(History + (row * ACTIVE_COUNT + step) * MODULUS + states, groups, states < MODULUS)

    negative_scores = tl.where(states != ACCEPTED, dp, -float("inf"))
    negative_max = tl.max(negative_scores, 0)
    exists = negative_max != -float("inf")
    negative_state = tl.min(tl.where(negative_scores == negative_max, states, STATES), 0)
    negative_state = tl.where(exists, negative_state, ACCEPTED)
    positive_state = tl.full((), ACCEPTED, tl.int32)
    # Backtracking reads history written by other lanes/warps of this program.
    tl.debug_barrier()
    for reverse in range(ACTIVE_COUNT):
        step = ACTIVE_COUNT - 1 - reverse
        slot = tl.load(Active + step)
        history_offset = (row * ACTIVE_COUNT + step) * MODULUS
        positive_group = tl.load(History + history_offset + positive_state)
        negative_group = tl.load(History + history_offset + negative_state)
        value_offset = (row * SLOTS + slot) * MODULUS
        positive_id = tl.load(Ids + value_offset + positive_group)
        negative_id = tl.load(Ids + value_offset + negative_group)
        tl.store(Positive + row * SLOTS + slot, positive_id)
        tl.store(Negative + row * SLOTS + slot, negative_id)
        positive_state = (positive_state - positive_group + MODULUS) % MODULUS
        negative_state = (negative_state - negative_group + MODULUS) % MODULUS
    tl.store(Exists + row, exists)


def checksum_paths(values, ids, active, accepted, *, digit_ties=False):
    """Search [batch, slots, remainder] maxima and original alternative IDs.

    The caller groups all alternatives with a single batched reduction. This
    kernel keeps the checksum recurrence and backtracking on the device in one
    launch, including deterministic ties and absent-negative handling.
    """
    batch, slots, modulus = values.shape
    positive = torch.empty((batch, slots), dtype=torch.long, device=values.device)
    negative = torch.empty_like(positive)
    exists = torch.empty(batch, dtype=torch.bool, device=values.device)
    history = torch.empty((batch, active.numel(), modulus), dtype=torch.int32, device=values.device)
    with torch.cuda.device(values.device):
        _checksum_paths[(batch,)](
            values, ids, active, history, positive, negative, exists,
            slots, active.numel(), modulus, accepted,
            triton.next_power_of_2(modulus), triton.next_power_of_2(slots), digit_ties,
            num_warps=4 if modulus > 10 else 1,
            enable_fp_fusion=False,
        )
    return positive, negative, exists
