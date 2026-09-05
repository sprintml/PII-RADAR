"""Fused exact numeric component maxima and field-level competitor assembly."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _maximum(values, accepted, numbers, BLOCK: tl.constexpr):
    masked = tl.where(accepted, values, -float("inf"))
    best = tl.max(masked, 0)
    choice = tl.min(tl.where(masked == best, numbers, BLOCK), 0)
    return best, choice


@triton.jit
def _component_maxima(Scores, Metadata, Components, Values, Numbers, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    component = tl.load(Components + tl.program_id(0))
    kind = tl.load(Metadata + component * 10)
    # Raw date components are read directly during calendar assembly.
    if kind != 2:
        number = tl.arange(0, BLOCK)
        start = tl.load(Metadata + component * 10 + 3)
        scores = tl.load(Scores + start + number, number < COUNT, -float("inf"))
        if kind == 1:
            leap = (number % 4 == 0) & ((number % 100 != 0) | (number % 400 == 0))
            zero_score, zero_number = _maximum(scores, number == 0, number, BLOCK)
            ordinary_score, ordinary_number = _maximum(scores, (number > 0) & ~leap & (number < COUNT), number, BLOCK)
            leap_score, leap_number = _maximum(scores, (number > 0) & leap & (number < COUNT), number, BLOCK)
            tl.store(Values + component * 3, zero_score)
            tl.store(Values + component * 3 + 1, ordinary_score)
            tl.store(Values + component * 3 + 2, leap_score)
            tl.store(Numbers + component * 3, zero_number)
            tl.store(Numbers + component * 3 + 1, ordinary_number)
            tl.store(Numbers + component * 3 + 2, leap_number)
        else:
            minimum = tl.load(Metadata + component * 10 + 1)
            maximum = tl.load(Metadata + component * 10 + 2)
            accepted = (number >= minimum) & (number <= maximum)
            positive_score, positive = _maximum(scores, accepted & (number < COUNT), number, BLOCK)
            negative_score, negative = _maximum(scores, ~accepted & (number < COUNT), number, BLOCK)
            tl.store(Values + component * 3, positive_score)
            tl.store(Values + component * 3 + 1, negative_score)
            tl.store(Numbers + component * 3, positive)
            tl.store(Numbers + component * 3 + 1, negative)


@triton.jit
def _factor_choices(Requests, SelectedRequests, Values, Numbers, SelectedNumbers, Exists):
    request = tl.load(SelectedRequests + tl.program_id(0))
    count = tl.load(Requests + request * 6 + 1)
    factors = tl.arange(0, 4)
    components = tl.load(Requests + request * 6 + 2 + factors, factors < count, 0)
    valid_values = tl.load(Values + components * 3, factors < count, 0.0)
    invalid_values = tl.load(Values + components * 3 + 1, factors < count, -float("inf"))
    deltas = invalid_values - valid_values
    maximum = tl.max(deltas, 0)
    first = tl.min(tl.where(deltas == maximum, factors, 4), 0)
    exists = (maximum > -float("inf")) & (maximum < float("inf"))
    negative_choices = ((deltas > 0) | (factors == first)) & exists
    positive = tl.load(Numbers + components * 3, factors < count, 0)
    negative = tl.load(Numbers + components * 3 + negative_choices.to(tl.int32), factors < count, 0)
    tl.store(SelectedNumbers + components * 2, positive, factors < count)
    tl.store(SelectedNumbers + components * 2 + 1, negative, factors < count)
    tl.store(Exists + request, exists)


@triton.jit
def _days(month, leap):
    return tl.where(month == 2, tl.where(leap, 29, 28),
                    tl.where((month == 4) | (month == 6) | (month == 9) | (month == 11), 30, 31))


@triton.jit
def _date_choices(Scores, Metadata, Requests, SelectedRequests, Values, Numbers, SelectedNumbers, Exists,
                  BLOCK: tl.constexpr):
    request = tl.load(SelectedRequests + tl.program_id(0))
    order = tl.load(Requests + request * 6)
    year_component = tl.load(Requests + request * 6 + 2)
    first_component = tl.load(Requests + request * 6 + 3)
    second_component = tl.load(Requests + request * 6 + 4)
    first_start = tl.load(Metadata + first_component * 10 + 3)
    second_start = tl.load(Metadata + second_component * 10 + 3)
    first_count = tl.load(Metadata + first_component * 10 + 9)
    second_count = tl.load(Metadata + second_component * 10 + 9)
    index = tl.arange(0, BLOCK)
    # Padding the two numeric axes to 100 preserves their original lexicographic
    # tie order while permitting every one-/two-digit layout in one launch.
    year = index // 10000
    first = (index // 100) % 100
    second = index % 100
    in_domain = (year < 3) & (first < first_count) & (second < second_count)
    year_scores = tl.load(Values + year_component * 3 + year, year < 3, -float("inf"))
    first_scores = tl.load(Scores + first_start + first, first < first_count, -float("inf"))
    second_scores = tl.load(Scores + second_start + second, second < second_count, -float("inf"))
    # Keep the same two FP32 additions as the reference date Cartesian product.
    scores = (year_scores + first_scores) + second_scores
    direct = (first >= 1) & (first <= 12) & (second >= 1) & (second <= _days(first, year == 2))
    reverse = (second >= 1) & (second <= 12) & (first >= 1) & (first <= _days(second, year == 2))
    valid = (year != 0) & tl.where(order == 1, reverse, tl.where(order == 2, direct | reverse, direct))
    positive_value, positive = _maximum(scores, in_domain & valid, index, BLOCK)
    negative_value, negative = _maximum(scores, in_domain & ~valid, index, BLOCK)
    exists = (negative_value > -float("inf")) & (negative_value < float("inf"))
    negative = tl.where(exists, negative, positive)
    positive_year = tl.load(Numbers + year_component * 3 + positive // 10000)
    negative_year = tl.load(Numbers + year_component * 3 + negative // 10000)
    tl.store(SelectedNumbers + year_component * 2, positive_year)
    tl.store(SelectedNumbers + year_component * 2 + 1, negative_year)
    tl.store(SelectedNumbers + first_component * 2, (positive // 100) % 100)
    tl.store(SelectedNumbers + first_component * 2 + 1, (negative // 100) % 100)
    tl.store(SelectedNumbers + second_component * 2, positive % 100)
    tl.store(SelectedNumbers + second_component * 2 + 1, negative % 100)
    tl.store(Exists + request, exists)


@triton.jit
def _numeric_tokens(Logits, Slots, Numbers, DigitIds, Positive, Negative,
                    stride_batch, stride_position, stride_token, count,
                    BLOCK: tl.constexpr):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Slots + slot * 5, slot < count, 0)
    position = tl.load(Slots + slot * 5 + 1, slot < count, 0)
    component = tl.load(Slots + slot * 5 + 2, slot < count, -1)
    place = tl.load(Slots + slot * 5 + 3, slot < count, 1)
    constant = tl.load(Slots + slot * 5 + 4, slot < count, 0)
    positive_number = tl.load(Numbers + component * 2, (slot < count) & (component >= 0), 0)
    negative_number = tl.load(Numbers + component * 2 + 1, (slot < count) & (component >= 0), 0)
    positive = tl.load(DigitIds + (positive_number // place) % 10)
    negative = tl.load(DigitIds + (negative_number // place) % 10)
    # Expiry years are unconstrained digits; their common best choices still
    # need to match the reference's first-domain-alternative tie policy.
    digits = tl.arange(0, 16)
    digit_ids = tl.load(DigitIds + digits, digits < 10, 2147483647)
    free = (slot < count) & (component < 0) & (constant < 0)
    logits = tl.load(Logits + row[:, None] * stride_batch + position[:, None] * stride_position
                     + digit_ids[None, :] * stride_token, free[:, None] & (digits[None, :] < 10), -float("inf")).to(tl.float32)
    maxima = tl.max(logits, 1)
    free_ids = tl.min(tl.where(logits == maxima[:, None], digit_ids[None, :], 2147483647), 1)
    base = tl.where(constant >= 0, constant, free_ids)
    tl.store(Positive + slot, tl.where(component >= 0, positive, base), slot < count)
    tl.store(Negative + slot, tl.where(component >= 0, negative, base), slot < count)


def numeric_paths(logits, scores, components, requests, slots, digit_ids, grouped, factor_requests, date_requests):
    values = torch.empty((components.shape[0], 3), device=logits.device, dtype=torch.float32)
    numbers = torch.empty((components.shape[0], 3), device=logits.device, dtype=torch.int32)
    selected = torch.empty((components.shape[0], 2), device=logits.device, dtype=torch.int32)
    exists = torch.empty(requests.shape[0], device=logits.device, dtype=torch.bool)
    positive = torch.empty(slots.shape[0], device=logits.device, dtype=torch.long)
    negative = torch.empty_like(positive)
    with torch.cuda.device(logits.device):
        for width, indices in grouped.items():
            count = 10 ** width
            _component_maxima[(indices.numel(),)](
                scores, components, indices, values, numbers, count, triton.next_power_of_2(count),
                num_warps=8 if width == 4 else 4, enable_fp_fusion=False,
            )
        if factor_requests.numel():
            _factor_choices[(factor_requests.numel(),)](
                requests, factor_requests, values, numbers, selected, exists, num_warps=1,
            )
        if date_requests.numel():
            _date_choices[(date_requests.numel(),)](
                scores, components, requests, date_requests, values, numbers, selected, exists,
                32768, num_warps=8, enable_fp_fusion=False,
            )
        _numeric_tokens[(triton.cdiv(slots.shape[0], 128),)](
            logits, slots, selected, digit_ids, positive, negative,
            *logits.stride(), slots.shape[0], 128, num_warps=4,
        )
    return positive, negative, exists
