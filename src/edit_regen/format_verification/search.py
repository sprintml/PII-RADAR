"""Exact maximum-score semantic competitors on fixed token-slot domains.

Search is discrete and detached. Returned integers index each slot's supplied
alternatives; callers must gather scores from their original logits for loss.
There is no vocabulary top-k approximation or additional decoder forward pass.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Sequence
from dataclasses import dataclass, field as dataclass_field
from functools import lru_cache

import torch
from torch import Tensor

from .semantics import (
    MONTHS,
    SEMANTIC_FIELDS,
    date_layout,
    email_marker_spans,
    expiry_layout,
    rule_name,
    semantic_valid,
)


Fragments = tuple[tuple[str, ...], ...]


class _Domains:
    """Cheap cache key for immutable, catalog-owned fragment domains.

    Hashing a tuple normally walks every BPE alternative again on every cache
    hit. Domain identities are sufficient here; retaining their references in
    the key prevents object-id reuse from aliasing an unrelated domain.
    """

    __slots__ = ("fragments", "identities", "_hash")

    def __init__(self, fragments: Fragments):
        self.fragments = fragments
        self.identities = tuple(map(id, fragments))
        self._hash = hash(self.identities)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return isinstance(other, _Domains) and self.identities == other.identities


@dataclass(frozen=True)
class SemanticPaths:
    valid: tuple[int, ...] | None
    invalid: tuple[int, ...] | None
    reason: str | None = None


@dataclass
class _Arrays:
    cpu: tuple[Tensor, ...]
    devices: dict[str, tuple[Tensor, ...]] = dataclass_field(default_factory=dict)

    def on(self, device: torch.device) -> tuple[Tensor, ...]:
        key = str(device)
        if key not in self.devices:
            self.devices[key] = tuple(array.to(device) for array in self.cpu)
        return self.devices[key]


def _work_scores(scores: Sequence[Tensor]) -> tuple[Tensor, ...]:
    return tuple(score.detach().to(torch.float64 if score.dtype == torch.float64 else torch.float32) for score in scores)


def _result(valid: tuple[int, ...] | None, invalid: tuple[int, ...] | None) -> SemanticPaths:
    return SemanticPaths(valid, invalid, "no_invalid_candidate" if invalid is None else None)


def _score_path(scores: Sequence[Tensor], path: tuple[int, ...]) -> Tensor:
    return torch.stack([score[index] for score, index in zip(scores, path, strict=True)]).sum()


def _group_best(score: Tensor, codes: Tensor, count: int) -> tuple[Tensor, Tensor]:
    """Maximum and deterministic first alternative for each static class."""
    values = score.new_full((count,), -torch.inf)
    values.scatter_reduce_(0, codes, score, reduce="amax", include_self=True)
    indices = torch.arange(score.numel(), device=score.device)
    winners = torch.where(score == values[codes], indices, score.numel())
    ids = torch.full((count,), score.numel(), device=score.device, dtype=torch.long)
    ids.scatter_reduce_(0, codes, winners, reduce="amin", include_self=True)
    return values, ids.clamp_max(max(0, score.numel() - 1))


def _group_best_batched(score: Tensor, codes: Tensor, count: int) -> tuple[Tensor, Tensor]:
    batch, alternatives = score.shape
    expanded_codes = codes[None, :].expand(batch, -1)
    values = score.new_full((batch, count), -torch.inf)
    values.scatter_reduce_(1, expanded_codes, score, reduce="amax", include_self=True)
    indices = torch.arange(alternatives, device=score.device)[None, :].expand(batch, -1)
    winners = torch.where(score == values.gather(1, expanded_codes), indices, alternatives)
    ids = torch.full((batch, count), alternatives, device=score.device, dtype=torch.long)
    ids.scatter_reduce_(1, expanded_codes, winners, reduce="amin", include_self=True)
    return values, ids.clamp_max(max(0, alternatives - 1))


@lru_cache(maxsize=128)
def _product_layout(lengths: tuple[int, ...]) -> _Arrays:
    starts: list[int] = []
    groups: list[int] = []
    for position, length in enumerate(lengths):
        starts.append(len(groups))
        groups.extend([position] * length)
    return _Arrays((torch.tensor(starts, dtype=torch.long), torch.tensor(groups, dtype=torch.long)))


def _product_paths(scores: Sequence[Tensor], masks: Sequence[Tensor]) -> SemanticPaths:
    """Exact product-language positive and complement negative.

    Flatten ragged slots to perform two grouped reductions, avoiding one device
    synchronization and several kernels for every individual token position.
    """
    starts, groups = _product_layout(tuple(score.numel() for score in scores)).on(scores[0].device)
    flat_scores, flat_masks = torch.cat(tuple(scores)), torch.cat(tuple(masks))
    valid_values, valid_flat = _group_best(flat_scores.masked_fill(~flat_masks, -torch.inf), groups, len(scores))
    invalid_values, invalid_flat = _group_best(flat_scores.masked_fill(flat_masks, -torch.inf), groups, len(scores))
    if not bool(torch.isfinite(valid_values).all()):
        return SemanticPaths(None, None, "unsupported_layout")
    valid_ids, invalid_ids = valid_flat - starts, invalid_flat - starts
    deltas = invalid_values - valid_values
    position = deltas.argmax()
    negative = torch.where(deltas > 0, invalid_ids, valid_ids)
    negative[position] = invalid_ids[position]
    paths = torch.stack((valid_ids, negative)).tolist()
    return _result(tuple(paths[0]), tuple(paths[1]) if bool(torch.isfinite(deltas[position])) else None)


def _modular_spec(kind: str, fragments: Fragments) -> _Arrays:
    return _modular_spec_cached(kind, _Domains(fragments))


@lru_cache(maxsize=128)
def _modular_spec_cached(kind: str, domains: _Domains) -> _Arrays:
    fragments = domains.fragments
    reference = "".join(options[0] for options in fragments)
    modulus = 10 if kind == "luhn" else 97
    weights: dict[int, int] = {}
    if kind == "luhn":
        positions = [index for index, character in enumerate(reference) if "0" <= character <= "9"]
        weights = {position: int((len(positions) - index) % 2 == 0) for index, position in enumerate(positions)}
    else:
        positions = [index for index, character in enumerate(reference) if character != " "]
        rotated = positions[4:] + positions[:4]
        trailing = 0
        for position in reversed(rotated):
            weights[position] = pow(10, trailing, 97)
            trailing += 1 if reference[position].isdigit() else 2
    group_codes: list[Tensor] = []
    offset = 0
    for alternatives in fragments:
        codes: list[int] = []
        for fragment in alternatives:
            residue = 0
            checkable = len(fragment) == len(alternatives[0])
            for index, character in enumerate(fragment):
                absolute = offset + index
                if absolute not in weights:
                    checkable &= character in (" -" if kind == "luhn" else " ")
                    continue
                if kind == "luhn":
                    if character not in "0123456789":
                        checkable = False
                        continue
                    digit = int(character)
                    transformed = digit * 2 if weights[absolute] else digit
                    residue += transformed - 9 if transformed > 9 else transformed
                else:
                    upper = character.upper()
                    if len(upper) != 1 or not ("0" <= upper <= "9" or "A" <= upper <= "Z"):
                        checkable = False
                        continue
                    number = int(upper) if "0" <= upper <= "9" else ord(upper) - ord("A") + 10
                    # The supplied domain preserves letter/digit positions.
                    expected_digit = reference[absolute].isdigit()
                    if expected_digit != ("0" <= upper <= "9"):
                        checkable = False
                    residue += number * weights[absolute]
            codes.append(residue % modulus if checkable else modulus)
        group_codes.append(torch.tensor(codes, dtype=torch.long))
        offset += len(alternatives[0])
    states = torch.arange(modulus)
    predecessors = (states[:, None] - states[None, :]) % modulus
    return _Arrays((*group_codes, predecessors))


def _modular_paths_with_lexical_invalid(kind: str, fragments: Fragments, scores: Sequence[Tensor]) -> SemanticPaths:
    modulus, accepted = (10, 0) if kind == "luhn" else (97, 1)
    arrays = _modular_spec(kind, fragments).on(scores[0].device)
    codes, predecessors = arrays[:-1], arrays[-1]
    state_scores = scores[0].new_full((modulus,), -torch.inf)
    state_scores[0] = 0
    histories: list[tuple[Tensor, Tensor]] = []
    for score, code in zip(scores, codes, strict=True):
        group_values, group_ids = _group_best(score, code, modulus + 1)
        candidates = state_scores[predecessors] + group_values[:modulus][None, :]
        state_scores, chosen_group = candidates.max(-1)
        histories.append((predecessors.gather(1, chosen_group[:, None]).squeeze(1), group_ids[chosen_group]))

    def recover(state: Tensor) -> tuple[int, ...]:
        path = []
        for previous, ids in reversed(histories):
            path.append(ids[state])
            state = previous[state]
        return tuple(torch.stack(list(reversed(path))).tolist())

    if not bool(torch.isfinite(state_scores[accepted])):
        return SemanticPaths(None, None, "unsupported_layout")
    positive = recover(torch.tensor(accepted, device=scores[0].device))
    negative_scores = state_scores.clone()
    negative_scores[accepted] = -torch.inf
    negative_state = negative_scores.argmax()
    negative = recover(negative_state) if bool(torch.isfinite(negative_scores[negative_state])) else None
    # Include lexical-invalid alternatives in the complement if a custom
    # tokenizer exposes them. The standard catalog's ASCII domains avoid this.
    if any(bool((code == modulus).any()) for code in codes):
        lexical = _product_paths(scores, [code != modulus for code in codes])
        if lexical.invalid is not None and (negative is None or bool(_score_path(scores, lexical.invalid) > _score_path(scores, negative))):
            negative = lexical.invalid
    return _result(positive, negative)


def _modular_properties(kind: str, fragments: Fragments) -> tuple[tuple[int, ...], int, bool]:
    return _modular_properties_cached(kind, _Domains(fragments))


@lru_cache(maxsize=128)
def _modular_properties_cached(kind: str, domains: _Domains) -> tuple[tuple[int, ...], int, bool]:
    fragments = domains.fragments
    modulus = 10 if kind == "luhn" else 97
    active: list[int] = []
    fixed_residue = 0
    lexical_invalid = False
    for position, codes in enumerate(_modular_spec(kind, fragments).cpu[:-1]):
        distinct = codes.unique().tolist()
        lexical_invalid |= modulus in distinct
        if len(distinct) == 1 and distinct[0] != modulus:
            fixed_residue += distinct[0]
        else:
            active.append(position)
    return tuple(active), fixed_residue % modulus, lexical_invalid


@lru_cache(maxsize=128)
def _modular_group_layout(kind: str, domains: _Domains) -> _Arrays:
    modulus = 10 if kind == "luhn" else 97
    codes = _modular_spec_cached(kind, domains).cpu[:-1]
    starts: list[int] = []
    offset = 0
    for code in codes:
        starts.append(offset)
        offset += code.numel()
    active = _modular_properties_cached(kind, domains)[0]
    return _Arrays((torch.cat([code + position * modulus for position, code in enumerate(codes)]),
                    torch.tensor(starts, dtype=torch.long), torch.tensor(active, dtype=torch.long)))


def _cuda_modular_paths(kind: str, fragments: Fragments, scores: Sequence[Tensor], accepted: int):
    if scores[0].device.type != "cuda" or scores[0].dtype != torch.float32:
        return None
    try:
        from ._modular_kernels import checksum_paths
    except ImportError:
        return None
    modulus = 10 if kind == "luhn" else 97
    codes, starts, active = _modular_group_layout(kind, _Domains(fragments)).on(scores[0].device)
    # A single reduction covers every slot; the old implementation issued a
    # separate scatter, max and backtracking kernel for every checksum digit.
    values, ids = _group_best_batched(torch.cat(tuple(scores), -1), codes, len(scores) * modulus)
    values = values.reshape(scores[0].shape[0], len(scores), modulus)
    ids = ids.reshape_as(values) - starts[None, :, None]
    return checksum_paths(values, ids, active, accepted)


@torch.no_grad()
def best_modular_paths(
    kind: str, fragments: Fragments, scores: Sequence[Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    """Batch exact checksum searches sharing identical token-slot domains.

    Each score tensor is [batch, alternatives_for_this_slot]. Return positive
    and negative alternative indices [batch, slots], plus a [batch] boolean
    saying whether a negative exists. All rows must have an attainable valid
    candidate; callers establish that from valid targets. This fast interface
    requires grammar-compatible ASCII domains, as supplied by our catalog.
    """
    if kind not in {"luhn", "iban"}:
        raise ValueError("kind must be 'luhn' or 'iban'")
    if not scores or len(scores) != len(fragments):
        raise ValueError("one batched score tensor is required per token slot")
    batch = scores[0].shape[0]
    if any(score.ndim != 2 or score.shape != (batch, len(alternatives))
           for score, alternatives in zip(scores, fragments, strict=True)):
        raise ValueError("scores must have shape [batch, alternatives_for_this_slot]")
    active, fixed_residue, lexical_invalid = _modular_properties(kind, fragments)
    if lexical_invalid:
        raise ValueError("batched checksum search requires grammar-compatible ASCII domains")
    scores = _work_scores(scores)
    modulus, accepted = (10, 0) if kind == "luhn" else (97, 1)
    accepted = (accepted - fixed_residue) % modulus
    fused = _cuda_modular_paths(kind, fragments, scores, accepted)
    if fused is not None:
        return fused
    arrays = _modular_spec(kind, fragments).on(scores[0].device)
    codes, predecessors = arrays[:-1], arrays[-1]
    dp = scores[0].new_full((batch, modulus), -torch.inf)
    dp[:, 0] = 0
    histories: list[tuple[int, Tensor, Tensor]] = []
    for position in active:
        score, code = scores[position], codes[position]
        group_values, group_ids = _group_best_batched(score, code, modulus)
        candidates = dp[:, predecessors] + group_values[:, None, :]
        dp, chosen_group = candidates.max(-1)
        previous = predecessors[None, :, :].expand(batch, -1, -1).gather(2, chosen_group[..., None]).squeeze(-1)
        histories.append((position, previous, group_ids.gather(1, chosen_group)))
    # Scores at single-residue slots are shared by all checksum competitors.
    # They can be optimized independently and omitted from the DP entirely.
    base = torch.stack([score.argmax(-1) for score in scores], -1)

    def recover(state: Tensor) -> Tensor:
        path = base.clone()
        for position, previous, ids in reversed(histories):
            path[:, position] = ids.gather(1, state[:, None]).squeeze(1)
            state = previous.gather(1, state[:, None]).squeeze(1)
        return path

    valid = recover(torch.full((batch,), accepted, device=dp.device, dtype=torch.long))
    invalid_scores = dp.clone()
    invalid_scores[:, accepted] = -torch.inf
    invalid_values, invalid_states = invalid_scores.max(-1)
    invalid_exists = torch.isfinite(invalid_values)
    invalid = recover(invalid_states)
    # Unreachable states can have sentinel ids; make absent negative rows safe
    # to gather before the caller applies invalid_exists.
    invalid = torch.where(invalid_exists[:, None], invalid, valid)
    return valid, invalid, invalid_exists


def _modular_paths(kind: str, fragments: Fragments, scores: Sequence[Tensor]) -> SemanticPaths:
    if _modular_properties(kind, fragments)[2]:
        return _modular_paths_with_lexical_invalid(kind, fragments, scores)
    valid, invalid, exists = best_modular_paths(kind, fragments, [score[None, :] for score in scores])
    paths = torch.stack((valid[0], invalid[0])).tolist()
    return _result(tuple(paths[0]), tuple(paths[1]) if bool(exists[0]) else None)


@lru_cache(maxsize=64)
def _luhn_group_layout(size: int) -> _Arrays:
    inverse = torch.tensor((0, 5, 1, 6, 2, 7, 3, 8, 4, 9), dtype=torch.long)
    plain = torch.arange(10)
    return _Arrays((torch.stack([inverse if (size - position) % 2 == 0 else plain for position in range(size)]),
                    torch.arange(size)))


def _cuda_luhn_paths(working: Tensor):
    if working.device.type != "cuda" or working.dtype != torch.float32:
        return None
    try:
        from ._modular_kernels import checksum_paths
    except ImportError:
        return None
    inverse, active = _luhn_group_layout(working.shape[1]).on(working.device)
    ids = inverse[None].expand(working.shape[0], -1, -1).contiguous()
    values = working.gather(-1, ids)
    positive, negative, _ = checksum_paths(values, ids, active, 0, digit_ties=True)
    return positive, negative


@torch.no_grad()
def best_luhn_paths(digit_logits: Tensor) -> tuple[Tensor, Tensor]:
    """Batched short-input-capable Luhn helper, including exhaustive-test cases.

    Input is [..., number_of_digits, 10], output paths have shape [..., digits].
    The public field rule separately requires at least twelve digits.
    """
    if digit_logits.ndim < 2 or digit_logits.shape[-1] != 10 or digit_logits.shape[-2] < 1:
        raise ValueError("digit_logits must have shape [..., number_of_digits, 10]")
    size = digit_logits.shape[-2]
    flattened = digit_logits.detach().reshape(-1, size, 10)
    working = flattened.to(torch.float64 if flattened.dtype == torch.float64 else torch.float32)
    fused = _cuda_luhn_paths(working)
    if fused is not None:
        return tuple(path.reshape(*digit_logits.shape[:-2], size) for path in fused)
    batch = working.shape[0]
    states = torch.arange(10, device=working.device)
    dp = working.new_full((batch, 10), -torch.inf)
    dp[:, 0] = 0
    histories: list[tuple[Tensor, Tensor]] = []
    for position in range(size):
        transformed = states * 2 if (size - position) % 2 == 0 else states
        transformed = torch.where(transformed > 9, transformed - 9, transformed)
        predecessors = (states[:, None] - transformed[None, :]) % 10
        candidates = dp[:, predecessors] + working[:, position, None, :]
        dp, digit = candidates.max(-1)
        previous = predecessors[None, :, :].expand(batch, -1, -1).gather(2, digit[..., None]).squeeze(-1)
        histories.append((previous, digit))

    def recover(final: Tensor) -> Tensor:
        path = []
        for previous, digit in reversed(histories):
            path.append(digit.gather(1, final[:, None]).squeeze(1))
            final = previous.gather(1, final[:, None]).squeeze(1)
        return torch.stack(list(reversed(path)), -1).reshape(*digit_logits.shape[:-2], size)

    valid = recover(torch.zeros(batch, dtype=torch.long, device=working.device))
    invalid_scores = dp.clone()
    invalid_scores[:, 0] = -torch.inf
    invalid = recover(invalid_scores.argmax(-1))
    return valid, invalid


@dataclass
class _Component:
    positions: tuple[int, ...]
    values: Tensor
    paths: Tensor


@dataclass
class _ComponentSpec:
    positions: tuple[int, ...]
    group_counts: tuple[int, ...]
    category_count: int
    arrays: _Arrays
    # Only finite word sets need an explicit complement search.
    accepted_rows: tuple[tuple[int, ...], ...] = ()


def _offsets(fragments: Fragments) -> list[tuple[int, int]]:
    return _offsets_cached(_Domains(fragments))


@lru_cache(maxsize=512)
def _offsets_cached(domains: _Domains) -> list[tuple[int, int]]:
    offset = 0
    result = []
    for alternatives in domains.fragments:
        length = len(alternatives[0])
        if any(len(fragment) != length for fragment in alternatives):
            raise ValueError("semantic search requires fixed character widths per token slot")
        result.append((offset, offset + length))
        offset += length
    return result


def _component_spec(fragments: Fragments, span: tuple[int, int], kind: str) -> _ComponentSpec:
    return _component_spec_cached(_Domains(fragments), span, kind)


@lru_cache(maxsize=256)
def _component_spec_cached(domains: _Domains, span: tuple[int, int], kind: str) -> _ComponentSpec:
    fragments = domains.fragments
    offsets = _offsets(fragments)
    positions = tuple(index for index, (start, end) in enumerate(offsets) if start < span[1] and end > span[0])
    # A year, month, or octet has identical tables wherever it occurs in a
    # field. In particular, month-word tokenization must not cause another
    # enumeration of all 10,000 possible years.
    local_offsets = tuple((offsets[position][0] - span[0], offsets[position][1] - span[0]) for position in positions)
    tables = _component_tables(_Domains(tuple(fragments[position] for position in positions)), local_offsets, span[1] - span[0], kind)
    return _ComponentSpec(positions, tables.group_counts, tables.category_count, tables.arrays, tables.accepted_rows)


@lru_cache(maxsize=256)
def _component_tables(domains: _Domains, offsets: tuple[tuple[int, int], ...], width: int, kind: str) -> _ComponentSpec:
    fragments = domains.fragments
    positions = tuple(range(len(fragments)))
    substring_maps: list[dict[str, int]] = []
    codes: list[Tensor] = []
    slices: list[tuple[int, int]] = []
    for position in positions:
        start, end = offsets[position]
        lo, hi = max(start, 0), min(end, width)
        lookup: dict[str, int] = {}
        slot_codes: list[int] = []
        for fragment in fragments[position]:
            text = fragment[lo - start : hi - start]
            if kind == "month_name":
                text = text.lower()
            if text not in lookup:
                lookup[text] = len(lookup)
            slot_codes.append(lookup[text])
        substring_maps.append(lookup)
        slices.append((lo, hi))
        codes.append(torch.tensor(slot_codes, dtype=torch.long))
    choices, category_count = _component_choices(width, kind)
    rows: list[tuple[int, ...]] = []
    categories: list[int] = []
    for text, category in choices:
        row = tuple(lookup.get(text[lo:hi], -1) for lookup, (lo, hi) in zip(substring_maps, slices, strict=True))
        if -1 not in row:
            rows.append(row)
            categories.append(category)
    row_tensor = torch.tensor(rows, dtype=torch.long).reshape(len(rows), len(positions))
    return _ComponentSpec(
        positions, tuple(len(lookup) for lookup in substring_maps), category_count,
        _Arrays((*codes, row_tensor, torch.tensor(categories, dtype=torch.long))),
        tuple(rows) if kind == "month_name" else (),
    )


@lru_cache(maxsize=32)
def _component_choices(width: int, kind: str) -> tuple[tuple[tuple[str, int], ...], int]:
    if kind == "month_name":
        return tuple((name, month) for name, month in MONTHS.items() if len(name) == width), 13
    if width > 4 or width < 1:
        raise ValueError("numeric semantic components require one to four digits")
    if kind == "year":
        return tuple((f"{number:0{width}d}", 0 if number == 0 else 2 if calendar.isleap(number) else 1)
                     for number in range(10 ** width)), 3
    return tuple((f"{number:0{width}d}", number) for number in range(10 ** width)), 10 ** width


def _finite_complement(group_values: Sequence[Tensor], accepted_rows: tuple[tuple[int, ...], ...]) -> tuple[Tensor, Tensor]:
    """Best path outside a small finite set, by its first trie escape."""
    length = len(group_values)
    free_ids = torch.stack([values.argmax() for values in group_values])
    free_values = torch.stack([values[index] for values, index in zip(group_values, free_ids, strict=True)])
    if not accepted_rows:
        return free_values.sum(), free_ids
    # Trie nodes store their unique prefix and outgoing group ids.
    nodes: dict[tuple[int, ...], set[int]] = {}
    for row in accepted_rows:
        for depth in range(length):
            nodes.setdefault(row[:depth], set()).add(row[depth])
    candidates: list[Tensor] = []
    paths: list[Tensor] = []
    for prefix, outgoing in nodes.items():
        depth = len(prefix)
        values = group_values[depth].clone()
        values[list(outgoing)] = -torch.inf
        choice = values.argmax()
        path = free_ids.clone()
        if prefix:
            path[:depth] = torch.tensor(prefix, device=values.device)
        path[depth] = choice
        prefix_score = sum((group_values[index][identifier] for index, identifier in enumerate(prefix)), values.new_zeros(()))
        candidates.append(prefix_score + values[choice] + free_values[depth + 1 :].sum())
        paths.append(path)
    candidate_scores = torch.stack(candidates)
    best = candidate_scores.argmax()
    return candidate_scores[best], torch.stack(paths)[best]


def _component(fragments: Fragments, scores: Sequence[Tensor], span: tuple[int, int], kind: str) -> _Component:
    spec = _component_spec(fragments, span, kind)
    arrays = spec.arrays.on(scores[0].device)
    codes, rows, categories = arrays[:-2], arrays[-2], arrays[-1]
    grouped = [_group_best(scores[position], code, count)
               for position, code, count in zip(spec.positions, codes, spec.group_counts, strict=True)]
    values = scores[0].new_full((spec.category_count,), -torch.inf)
    paths = torch.zeros((spec.category_count, len(spec.positions)), device=scores[0].device, dtype=torch.long)
    if rows.shape[0]:
        row_scores = torch.stack([group_values[rows[:, index]] for index, (group_values, _) in enumerate(grouped)], -1).sum(-1)
        values, row_ids = _group_best(row_scores, categories, spec.category_count)
        chosen_rows = rows[row_ids]
        paths = torch.stack([ids[chosen_rows[:, index]] for index, (_, ids) in enumerate(grouped)], -1)
    if kind == "month_name":
        bad_score, bad_groups = _finite_complement([group_values for group_values, _ in grouped], spec.accepted_rows)
        values[0] = bad_score
        paths[0] = torch.stack([ids[group] for (_, ids), group in zip(grouped, bad_groups, strict=True)])
    return _Component(spec.positions, values, paths)


def _assemble(scores: Sequence[Tensor], components: Sequence[_Component], choices: Tensor) -> tuple[int, ...]:
    path = torch.stack([score.argmax() for score in scores])
    assigned: set[int] = set()
    for component, choice in zip(components, choices, strict=True):
        if assigned.intersection(component.positions):
            raise ValueError("one token crosses independent semantic components")
        assigned.update(component.positions)
        path[list(component.positions)] = component.paths[choice]
    return tuple(path.tolist())


@lru_cache(maxsize=64)
def _date_mask(order: str, first_count: int, second_count: int) -> _Arrays:
    mask = torch.zeros((3, first_count, second_count), dtype=torch.bool)
    for year_class in (1, 2):
        month_days = (0, 31, 29 if year_class == 2 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
        for first in range(first_count):
            for second in range(second_count):
                direct = 1 <= first <= 12 and 1 <= second <= month_days[first]
                reverse = 1 <= second <= 12 and 1 <= first <= month_days[second]
                mask[year_class, first, second] = reverse if order == "dmy" else direct or reverse if order == "either" else direct
    return _Arrays((mask,))


def _date_paths(target: str, fragments: Fragments, scores: Sequence[Tensor]) -> SemanticPaths:
    layout = date_layout(target)
    assert layout is not None
    year = _component(fragments, scores, layout.year, "year")
    first_kind = "month_name" if layout.named_month and layout.order == "mdy" else "number"
    second_kind = "month_name" if layout.named_month and layout.order == "dmy" else "number"
    first = _component(fragments, scores, layout.first, first_kind)
    second = _component(fragments, scores, layout.second, second_kind)
    values = year.values[:, None, None] + first.values[None, :, None] + second.values[None, None, :]
    mask = _date_mask(layout.order, first.values.numel(), second.values.numel()).on(scores[0].device)[0]
    components = (year, first, second)

    def winner(valid: bool) -> tuple[int, ...] | None:
        options = values.masked_fill(~mask if valid else mask, -torch.inf).flatten()
        index = options.argmax()
        if not bool(torch.isfinite(options[index])):
            return None
        choices = torch.stack((index // (first.values.numel() * second.values.numel()),
                               (index // second.values.numel()) % first.values.numel(), index % second.values.numel()))
        return _assemble(scores, components, choices)

    return _result(winner(True), winner(False))


def _binary_component(component: _Component, accepted: Tensor) -> _Component:
    options = torch.stack((component.values.masked_fill(~accepted, -torch.inf), component.values.masked_fill(accepted, -torch.inf)))
    values, choices = options.max(-1)
    return _Component(component.positions, values, component.paths[choices])


def _factor_paths(scores: Sequence[Tensor], factors: Sequence[_Component]) -> SemanticPaths:
    """Conjunction of independent factors, each with valid/invalid categories."""
    if not factors:
        return _result(tuple(torch.stack([score.argmax() for score in scores]).tolist()), None)
    values = torch.stack([component.values for component in factors])
    positive_choices = torch.zeros(len(factors), device=scores[0].device, dtype=torch.long)
    if not bool(torch.isfinite(values[:, 0]).all()):
        return SemanticPaths(None, None, "unsupported_layout")
    positive = _assemble(scores, factors, positive_choices)
    free_choices = values.argmax(-1)
    if bool((free_choices == 1).any()):
        return _result(positive, _assemble(scores, factors, free_choices))
    deltas = values[:, 1] - values[:, 0]
    position = deltas.argmax()
    if not bool(torch.isfinite(deltas[position])):
        return _result(positive, None)
    negative_choices = positive_choices.clone()
    negative_choices[position] = 1
    return _result(positive, _assemble(scores, factors, negative_choices))


def _expiry_paths(target: str, fragments: Fragments, scores: Sequence[Tensor]) -> SemanticPaths:
    span = expiry_layout(target)
    assert span is not None
    month = _component(fragments, scores, span, "number")
    numbers = torch.arange(month.values.numel(), device=scores[0].device)
    return _factor_paths(scores, [_binary_component(month, (numbers >= 1) & (numbers <= 12))])


def _ip_paths(target: str, fragments: Fragments, scores: Sequence[Tensor]) -> SemanticPaths:
    factors: list[_Component] = []
    occupied: set[int] = set()
    if "." in target:
        tail = re.search(r"[0-9]+(?:\.[0-9]+){3}$", target)
        assert tail is not None
        for match in re.finditer(r"[0-9]+", target[tail.start() :]):
            span = (tail.start() + match.start(), tail.start() + match.end())
            component = _component(fragments, scores, span, "number")
            occupied.update(component.positions)
            numbers = torch.arange(component.values.numel(), device=scores[0].device)
            minimum = 0 if span[1] - span[0] == 1 else 10 ** (span[1] - span[0] - 1)
            factors.append(_binary_component(component, (numbers >= minimum) & (numbers <= 255)))
    if ":" in target:
        for position, alternatives in enumerate(fragments):
            if position in occupied:
                continue
            accepted = torch.tensor([all(character in "0123456789abcdefABCDEF:." for character in text) for text in alternatives], device=scores[0].device)
            values = torch.stack((scores[position].masked_fill(~accepted, -torch.inf), scores[position].masked_fill(accepted, -torch.inf)))
            best, ids = values.max(-1)
            factors.append(_Component((position,), best, ids[:, None]))
    return _factor_paths(scores, factors)


def _local_masks(field: str, fragments: Fragments, marker_spans: tuple[tuple[int, int], ...] = ()) -> _Arrays:
    return _local_masks_cached(field, _Domains(fragments), marker_spans)


@lru_cache(maxsize=128)
def _local_masks_cached(field: str, domains: _Domains, marker_spans: tuple[tuple[int, int], ...]) -> _Arrays:
    fragments = domains.fragments
    masks = []
    offset = 0
    reference = "".join(alternatives[0] for alternatives in fragments)
    reserved: dict[int, str] = {}
    # Marker spelling comes from the target via a separate canonical encoding
    # in marker_spans: these spans have fixed @/[at]/(at)/[dot] widths.
    for start, end in marker_spans:
        original = reference[start:end]
        marker = "@" if end - start == 1 else "[dot]" if end - start == 5 else "(at)" if original.startswith("(") else "[at]"
        reserved.update({start + index: character for index, character in enumerate(marker)})
    for alternatives in fragments:
        local_reserved = tuple((position - offset, character) for position, character in reserved.items()
                               if offset <= position < offset + len(alternatives[0]))
        masks.append(_character_mask(field, _Domains((alternatives,)), local_reserved))
        offset += len(alternatives[0])
    return _Arrays(tuple(masks))


@lru_cache(maxsize=512)
def _character_mask(field: str, domain: _Domains, reserved: tuple[tuple[int, str], ...] = ()) -> Tensor:
    """Character checks depend on one slot, not all surrounding PII tokens."""
    reserved_map = dict(reserved)
    accepted = []
    for fragment in domain.fragments[0]:
        if field == "mac_address":
            valid = all(character in "0123456789abcdefABCDEF:-." for character in fragment)
        elif field == "ip_address":
            valid = all(character in "0123456789abcdefABCDEF:." for character in fragment)
        elif field == "cvv":
            valid = all(character in "0123456789" for character in fragment)
        else:
            valid = all(not character.isspace() and (index not in reserved_map or character.lower() == reserved_map[index])
                        for index, character in enumerate(fragment))
        accepted.append(valid)
    return torch.tensor(accepted, dtype=torch.bool)


def _finite_complement_batched(
    group_values: Sequence[Tensor], accepted_rows: tuple[tuple[int, ...], ...],
) -> tuple[Tensor, Tensor]:
    length = len(group_values)
    free_ids = torch.stack([values.argmax(-1) for values in group_values], -1)
    free_values = torch.stack([values.gather(1, free_ids[:, index, None]).squeeze(1)
                               for index, values in enumerate(group_values)], -1)
    if not accepted_rows:
        return free_values.sum(-1), free_ids
    nodes: dict[tuple[int, ...], set[int]] = {}
    for row in accepted_rows:
        for depth in range(length):
            nodes.setdefault(row[:depth], set()).add(row[depth])
    candidates: list[Tensor] = []
    paths: list[Tensor] = []
    for prefix, outgoing in nodes.items():
        depth = len(prefix)
        values = group_values[depth].clone()
        values[:, list(outgoing)] = -torch.inf
        best, choice = values.max(-1)
        path = free_ids.clone()
        if prefix:
            path[:, :depth] = torch.tensor(prefix, device=values.device)
        path[:, depth] = choice
        prefix_score = sum((group_values[index][:, identifier] for index, identifier in enumerate(prefix)), best.new_zeros(best.shape))
        candidates.append(prefix_score + best + free_values[:, depth + 1 :].sum(-1))
        paths.append(path)
    candidate_scores = torch.stack(candidates, -1)
    best_values, best = candidate_scores.max(-1)
    all_paths = torch.stack(paths, 1)
    return best_values, all_paths.gather(1, best[:, None, None].expand(-1, 1, length)).squeeze(1)


def _component_batched(fragments: Fragments, scores: Sequence[Tensor], span: tuple[int, int], kind: str) -> _Component:
    spec = _component_spec(fragments, span, kind)
    arrays = spec.arrays.on(scores[0].device)
    codes, rows, categories = arrays[:-2], arrays[-2], arrays[-1]
    grouped = [_group_best_batched(scores[position], code, count)
               for position, code, count in zip(spec.positions, codes, spec.group_counts, strict=True)]
    batch = scores[0].shape[0]
    values = scores[0].new_full((batch, spec.category_count), -torch.inf)
    paths = torch.zeros((batch, spec.category_count, len(spec.positions)), device=scores[0].device, dtype=torch.long)
    if rows.shape[0]:
        row_scores = torch.stack([group_values[:, rows[:, index]] for index, (group_values, _) in enumerate(grouped)], -1).sum(-1)
        values, row_ids = _group_best_batched(row_scores, categories, spec.category_count)
        chosen_rows = rows[row_ids]
        paths = torch.stack([ids.gather(1, chosen_rows[:, :, index]) for index, (_, ids) in enumerate(grouped)], -1)
    if kind == "month_name":
        bad_score, bad_groups = _finite_complement_batched([group_values for group_values, _ in grouped], spec.accepted_rows)
        values[:, 0] = bad_score
        paths[:, 0] = torch.stack([ids.gather(1, bad_groups[:, index, None]).squeeze(1)
                                   for index, (_, ids) in enumerate(grouped)], -1)
    return _Component(spec.positions, values, paths)


def _assemble_batched(scores: Sequence[Tensor], components: Sequence[_Component], choices: Tensor) -> Tensor:
    path = torch.stack([score.argmax(-1) for score in scores], -1)
    assigned: set[int] = set()
    for index, component in enumerate(components):
        if assigned.intersection(component.positions):
            raise ValueError("one token crosses independent semantic components")
        assigned.update(component.positions)
        selected = component.paths.gather(1, choices[:, index, None, None].expand(-1, 1, len(component.positions))).squeeze(1)
        path[:, list(component.positions)] = selected
    return path


def _date_paths_batched(target: str, fragments: Fragments, scores: Sequence[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    layout = date_layout(target)
    assert layout is not None
    year = _component_batched(fragments, scores, layout.year, "year")
    first_kind = "month_name" if layout.named_month and layout.order == "mdy" else "number"
    second_kind = "month_name" if layout.named_month and layout.order == "dmy" else "number"
    first = _component_batched(fragments, scores, layout.first, first_kind)
    second = _component_batched(fragments, scores, layout.second, second_kind)
    first_count, second_count = first.values.shape[-1], second.values.shape[-1]
    values = year.values[:, :, None, None] + first.values[:, None, :, None] + second.values[:, None, None, :]
    mask = _date_mask(layout.order, first_count, second_count).on(scores[0].device)[0]
    components = (year, first, second)

    def winner(valid: bool) -> tuple[Tensor, Tensor]:
        options = values.masked_fill(~mask[None] if valid else mask[None], -torch.inf).flatten(1)
        best, index = options.max(-1)
        choices = torch.stack((index // (first_count * second_count), (index // second_count) % first_count, index % second_count), -1)
        return _assemble_batched(scores, components, choices), torch.isfinite(best)

    positive, _ = winner(True)
    negative, exists = winner(False)
    return positive, torch.where(exists[:, None], negative, positive), exists


def _binary_component_batched(component: _Component, accepted: Tensor) -> _Component:
    options = torch.stack((component.values.masked_fill(~accepted[None], -torch.inf), component.values.masked_fill(accepted[None], -torch.inf)), 1)
    values, choices = options.max(-1)
    paths = component.paths.gather(1, choices[..., None].expand(-1, -1, len(component.positions)))
    return _Component(component.positions, values, paths)


def _factor_paths_batched(scores: Sequence[Tensor], factors: Sequence[_Component]) -> tuple[Tensor, Tensor, Tensor]:
    batch = scores[0].shape[0]
    if not factors:
        positive = torch.stack([score.argmax(-1) for score in scores], -1)
        return positive, positive, torch.zeros(batch, device=scores[0].device, dtype=torch.bool)
    values = torch.stack([component.values for component in factors], 1)
    positive_choices = torch.zeros((batch, len(factors)), device=scores[0].device, dtype=torch.long)
    positive = _assemble_batched(scores, factors, positive_choices)
    deltas = values[:, :, 1] - values[:, :, 0]
    maximum, position = deltas.max(-1)
    negative_choices = (deltas > 0).long()
    negative_choices.scatter_(1, position[:, None], 1)
    negative = _assemble_batched(scores, factors, negative_choices)
    exists = torch.isfinite(maximum)
    return positive, torch.where(exists[:, None], negative, positive), exists


def _product_component_batched(
    scores: Sequence[Tensor], positions: tuple[int, ...], masks: Sequence[Tensor],
) -> _Component:
    local_scores = tuple(scores[position] for position in positions)
    starts, groups = _product_layout(tuple(score.shape[1] for score in local_scores)).on(scores[0].device)
    flat_scores, flat_masks = torch.cat(local_scores, -1), torch.cat(tuple(masks))
    valid_values, valid_flat = _group_best_batched(flat_scores.masked_fill(~flat_masks[None], -torch.inf), groups, len(positions))
    invalid_values, invalid_flat = _group_best_batched(flat_scores.masked_fill(flat_masks[None], -torch.inf), groups, len(positions))
    valid_ids, invalid_ids = valid_flat - starts[None], invalid_flat - starts[None]
    deltas = invalid_values - valid_values
    maximum, position = deltas.max(-1)
    choose_invalid = deltas > 0
    choose_invalid.scatter_(1, position[:, None], True)
    negative = torch.where(choose_invalid, invalid_ids, valid_ids)
    negative = torch.where(torch.isfinite(maximum)[:, None], negative, valid_ids)
    negative_score = torch.where(choose_invalid, invalid_values, valid_values).sum(-1)
    return _Component(positions, torch.stack((valid_values.sum(-1), negative_score), -1), torch.stack((valid_ids, negative), 1))


def _ip_hex_masks(fragments: Fragments, positions: tuple[int, ...]) -> _Arrays:
    return _ip_hex_masks_cached(_Domains(fragments), positions)


@lru_cache(maxsize=128)
def _ip_hex_masks_cached(domains: _Domains, positions: tuple[int, ...]) -> _Arrays:
    fragments = domains.fragments
    return _Arrays(tuple(_character_mask("ip_address", _Domains((fragments[position],))) for position in positions))


def _ip_paths_batched(target: str, fragments: Fragments, scores: Sequence[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    factors: list[_Component] = []
    occupied: set[int] = set()
    if "." in target:
        tail = re.search(r"[0-9]+(?:\.[0-9]+){3}$", target)
        assert tail is not None
        for match in re.finditer(r"[0-9]+", target[tail.start() :]):
            span = (tail.start() + match.start(), tail.start() + match.end())
            component = _component_batched(fragments, scores, span, "number")
            occupied.update(component.positions)
            numbers = torch.arange(component.values.shape[-1], device=scores[0].device)
            minimum = 0 if span[1] - span[0] == 1 else 10 ** (span[1] - span[0] - 1)
            factors.append(_binary_component_batched(component, (numbers >= minimum) & (numbers <= 255)))
    if ":" in target:
        positions = tuple(position for position in range(len(fragments)) if position not in occupied)
        if positions:
            masks = _ip_hex_masks(fragments, positions).on(scores[0].device)
            factors.append(_product_component_batched(scores, positions, masks))
    return _factor_paths_batched(scores, factors)


@torch.no_grad()
def semantic_paths_batched(
    field: str, target: str, fragments: Fragments, scores: Sequence[Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact searches for instances sharing fragment domains and target layout.

    ``target`` is one valid representative; callers precheck every target before
    grouping. Each score tensor is [batch, slot_alternatives]. Results are two
    [batch, slots] index tensors and a [batch] negative-exists mask. Absent
    negative rows contain the positive path, so masked gathers remain safe.
    There is no per-row device synchronization. Unsupported component layouts
    raise ValueError, allowing callers to record the normal coverage reason.
    """
    if not scores or len(scores) != len(fragments):
        raise ValueError("one batched score tensor is required per token slot")
    batch = scores[0].shape[0]
    if any(score.ndim != 2 or score.shape != (batch, len(alternatives))
           for score, alternatives in zip(scores, fragments, strict=True)):
        raise ValueError("scores must have shape [batch, alternatives_for_this_slot]")
    scores = _work_scores(scores)
    if field in {"credit_card_number", "iban"}:
        return best_modular_paths("luhn" if field == "credit_card_number" else "iban", fragments, scores)
    if field == "date_of_birth":
        return _date_paths_batched(target, fragments, scores)
    if field == "card_expiry":
        span = expiry_layout(target)
        assert span is not None
        month = _component_batched(fragments, scores, span, "number")
        numbers = torch.arange(month.values.shape[-1], device=scores[0].device)
        return _factor_paths_batched(scores, [_binary_component_batched(month, (numbers >= 1) & (numbers <= 12))])
    if field == "ip_address":
        return _ip_paths_batched(target, fragments, scores)
    if field in {"mac_address", "cvv", "email"}:
        markers = email_marker_spans(target) if field == "email" else ()
        masks = _local_masks(field, fragments, markers).on(scores[0].device)
        component = _product_component_batched(scores, tuple(range(len(fragments))), masks)
        exists = torch.isfinite(component.values[:, 1])
        return component.paths[:, 0], component.paths[:, 1], exists
    raise ValueError("unsupported semantic field")


@torch.no_grad()
def semantic_paths(field: str, target: str, fragments: Fragments, scores: Sequence[Tensor]) -> SemanticPaths:
    """Find exact semantic valid/invalid winners in a target-slot language.

    A valid target establishes applicability. Unsupported or invalid training
    targets are never silently corrected. Components crossing token boundaries
    are supported, but a single token spanning two independent numeric fields
    is reported unsupported (the configured Qwen tokenizer splits all digits).
    """
    validity = semantic_valid(field, target)
    if validity is None:
        return SemanticPaths(None, None, "unsupported_layout")
    if not validity:
        return SemanticPaths(None, None, "invalid_target")
    if not fragments or len(fragments) != len(scores) or any(not alternatives for alternatives in fragments):
        return SemanticPaths(None, None, "unsupported_layout")
    if any(score.ndim != 1 or score.numel() != len(alternatives) for score, alternatives in zip(scores, fragments, strict=True)):
        raise ValueError("one 1D score vector is required for each fragment domain")
    scores = _work_scores(scores)
    try:
        if field == "credit_card_number":
            return _modular_paths("luhn", fragments, scores)
        if field == "iban":
            return _modular_paths("iban", fragments, scores)
        if field == "date_of_birth":
            return _date_paths(target, fragments, scores)
        if field == "card_expiry":
            return _expiry_paths(target, fragments, scores)
        if field == "ip_address":
            return _ip_paths(target, fragments, scores)
        if field in {"mac_address", "cvv", "email"}:
            markers = email_marker_spans(target) if field == "email" else ()
            masks = _local_masks(field, fragments, markers).on(scores[0].device)
            return _product_paths(scores, masks)
    except ValueError as error:
        if str(error) not in {
            "one token crosses independent semantic components",
            "numeric semantic components require one to four digits",
            "semantic search requires fixed character widths per token slot",
        }:
            raise
        return SemanticPaths(None, None, "unsupported_layout")
    return SemanticPaths(None, None, "unsupported_layout")
