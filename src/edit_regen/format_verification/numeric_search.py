"""Batch exact numeric semantic competitors across unrelated field layouts."""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

import torch

from .catalog import TokenAlternatives
from .search import _Arrays, _offsets, semantic_paths_batched
from .semantics import date_layout, expiry_layout


@dataclass(frozen=True)
class NumericRequest:
    row: int
    field: str
    target: str
    positions: tuple[int, ...]
    alternatives: tuple[TokenAlternatives, ...]
    fragments: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class NumericBatchResult:
    request_indices: tuple[int, ...]
    offsets: tuple[int, ...]
    positions: torch.Tensor
    valid_ids: torch.Tensor
    invalid_ids: torch.Tensor
    exists: torch.Tensor


@dataclass(frozen=True)
class _Component:
    slots: tuple[int, ...]
    # 0: bounded integer; 1: zero/common/leap year; 2: raw date component.
    kind: int
    minimum: int = 0
    maximum: int = 0


@dataclass(frozen=True)
class _Layout:
    components: tuple[_Component, ...]
    order: int | None
    # Retain identity-keyed domains so their IDs cannot be reused in the cache.
    alternatives: tuple[TokenAlternatives, ...]
    fragments: tuple[tuple[str, ...], ...]


@lru_cache(maxsize=4)
def _enumeration(width: int) -> _Arrays:
    values = torch.arange(10 ** width)
    digits = torch.stack([(values // 10 ** place) % 10 for place in reversed(range(width))], -1)
    return _Arrays((digits, torch.arange(width)))


class NumericBatchSearch:
    """Optimize canonical digit domains; expose other layouts for fallback.

    Requests must have valid training targets, as established by the caller.
    Numeric dates, expiry months and IPv4 octets share component enumeration
    and CUDA reductions regardless of field boundaries and punctuation. Named
    months, IPv6 and noncanonical token domains retain the existing searches.
    """

    def __init__(self, catalog):
        self.catalog = catalog
        self._layouts: OrderedDict[tuple, _Layout | None] = OrderedDict()
        self._digit_domain = catalog.alternatives(catalog.digit_ids[0])
        self._canonical_digits = (
            len(self._digit_domain.ids) == 10
            and set(self._digit_domain.ids) == set(catalog.digit_ids)
            and all(catalog.texts[identifier] == str(digit) for digit, identifier in enumerate(catalog.digit_ids))
        )
        self._digit_ids: dict[torch.device, torch.Tensor] = {}

    def _layout(self, request: NumericRequest) -> _Layout | None:
        if not self._canonical_digits:
            return None
        # Unsupported domains are not identity-cached: a None value would not
        # retain the corresponding objects and could allow id reuse.
        key = (request.field, re.sub(r"[0-9]", "#", request.target),
               tuple(id(domain) for domain in request.alternatives),
               tuple(id(domain) for domain in request.fragments))
        if key in self._layouts:
            self._layouts.move_to_end(key)
            return self._layouts[key]
        if len(request.positions) != len(request.alternatives) or len(request.fragments) != len(request.positions):
            raise ValueError("Numeric domains and positions must align")
        try:
            offsets = _offsets(request.fragments)
        except ValueError:
            return None
        for domain, fragments in zip(request.alternatives, request.fragments, strict=True):
            if domain.ids == self._digit_domain.ids and fragments == self._digit_domain.texts:
                continue
            if len(domain.ids) != 1 or any("0" <= char <= "9" for char in fragments[0]):
                return None
        spans: list[tuple[tuple[int, int], int, int, int]] = []
        order = None
        if request.field == "card_expiry":
            span = expiry_layout(request.target)
            if span is None:
                return None
            spans.append((span, 0, 1, 12))
        elif request.field == "ip_address":
            if ":" in request.target or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", request.target):
                return None
            for match in re.finditer(r"[0-9]+", request.target):
                width = match.end() - match.start()
                if not 1 <= width <= 3:
                    return None
                spans.append((match.span(), 0, 0 if width == 1 else 10 ** (width - 1), 255))
        elif request.field == "date_of_birth":
            layout = date_layout(request.target)
            if layout is None or layout.named_month:
                return None
            order = 1 if layout.order == "dmy" else 2 if layout.order == "either" else 0
            spans = [(layout.year, 1, 0, 0), (layout.first, 2, 0, 0), (layout.second, 2, 0, 0)]
        else:
            return None
        components = []
        occupied = set()
        for (start, end), kind, minimum, maximum in spans:
            slots = tuple(index for index, (lo, hi) in enumerate(offsets) if lo < end and hi > start)
            if (not slots or len(slots) != end - start or len(slots) > 4
                    or any(offsets[slot] != (start + index, start + index + 1) for index, slot in enumerate(slots))
                    or any(request.alternatives[slot].ids != self._digit_domain.ids for slot in slots)
                    or occupied.intersection(slots)):
                return None
            occupied.update(slots)
            components.append(_Component(slots, kind, minimum, maximum))
        result = _Layout(tuple(components), order, request.alternatives, request.fragments)
        self._layouts[key] = result
        if len(self._layouts) > 1024:
            self._layouts.popitem(last=False)
        return result

    @torch.no_grad()
    def compute(self, logits, requests) -> NumericBatchResult:
        if logits.ndim != 3 or not logits.is_floating_point():
            raise ValueError("Numeric logits must be floating point [batch, sequence, vocabulary]")
        if logits.shape[-1] < self.catalog.vocab_size:
            raise ValueError("Numeric logits do not cover the tokenizer vocabulary")
        requests = tuple(requests)
        for request in requests:
            if not isinstance(request.row, int) or not 0 <= request.row < logits.shape[0]:
                raise ValueError("Numeric request row is outside the logits batch")
            if not request.positions or any(not isinstance(position, int) or not 0 <= position < logits.shape[1]
                                            for position in request.positions):
                raise ValueError("Numeric request positions are outside the logits sequence")
        selected = [(index, request, layout) for index, request in enumerate(requests)
                    if (layout := self._layout(request)) is not None]
        offsets = [0]
        for _, request, _ in selected:
            offsets.append(offsets[-1] + len(request.positions))
        positions = torch.tensor([position for _, request, _ in selected for position in request.positions],
                                 device=logits.device, dtype=torch.long)
        if not selected:
            return NumericBatchResult((), (0,), positions, positions.clone(), positions.clone(),
                                      torch.empty(0, device=logits.device, dtype=torch.bool))
        if logits.device.type == "cuda" and logits.dtype in (torch.float16, torch.bfloat16, torch.float32):
            try:
                from ._numeric_kernels import numeric_paths
            except ImportError:
                numeric_paths = None
        else:
            numeric_paths = None
        if numeric_paths is None:
            valid, invalid, exists = self._reference(logits, selected)
        else:
            valid, invalid, exists = self._cuda(logits, selected, numeric_paths)
        return NumericBatchResult(tuple(index for index, _, _ in selected), tuple(offsets), positions, valid, invalid, exists)

    def _reference(self, logits, selected):
        # Group identical layouts in the portable path, preserving the existing
        # FP64 arithmetic and token-domain tie behavior without a CUDA kernel.
        grouped = {}
        for index, (_, request, layout) in enumerate(selected):
            grouped.setdefault(id(layout), []).append((index, request))
        results = [None] * len(selected)
        for group in grouped.values():
            request = group[0][1]
            rows = torch.tensor([item.row for _, item in group], device=logits.device)
            positions = torch.tensor([item.positions for _, item in group], device=logits.device)
            allowed = [self.catalog.ids_on(domain, logits.device) for domain in request.alternatives]
            scores = [logits[rows[:, None], positions[:, slot, None], ids] for slot, ids in enumerate(allowed)]
            positive, negative, exists = semantic_paths_batched(request.field, request.target, request.fragments, scores)
            positive = torch.stack([ids[positive[:, slot]] for slot, ids in enumerate(allowed)], -1)
            negative = torch.stack([ids[negative[:, slot]] for slot, ids in enumerate(allowed)], -1)
            for row, (index, _) in enumerate(group):
                results[index] = positive[row], negative[row], exists[row]
        return (torch.cat([item[0] for item in results]), torch.cat([item[1] for item in results]),
                torch.stack([item[2] for item in results]))

    def _cuda(self, logits, selected, numeric_paths):
        # Component rows: kind, minimum, maximum, score start, batch, four
        # decoder positions, candidate count. Request rows: date order (-1 for factors), count,
        # four component IDs. Slot rows: batch, position, component, decimal
        # place, constant token (-1 for a free digit).
        components, request_rows, slots = [], [], []
        widths = {width: [] for width in range(1, 5)}
        factor_requests, date_requests = [], []
        for request_index, (_, request, layout) in enumerate(selected):
            assigned = {}
            component_ids = []
            for component in layout.components:
                identifier = len(components)
                component_ids.append(identifier)
                width = len(component.slots)
                widths[width].append(identifier)
                local_positions = [request.positions[slot] for slot in component.slots]
                components.append([component.kind, component.minimum, component.maximum, 0, request.row,
                                   *local_positions, *([0] * (4 - width)), 10 ** width])
                for index, slot in enumerate(component.slots):
                    assigned[slot] = identifier, 10 ** (width - index - 1)
            request_rows.append([-1 if layout.order is None else layout.order, len(component_ids),
                                 *component_ids, *([-1] * (4 - len(component_ids)))])
            (factor_requests if layout.order is None else date_requests).append(request_index)
            for index, (position, domain) in enumerate(zip(request.positions, request.alternatives, strict=True)):
                component, place = assigned.get(index, (-1, 1))
                constant = domain.ids[0] if len(domain.ids) == 1 else -1
                slots.append([request.row, position, component, place, constant])
        start = 0
        for width, identifiers in widths.items():
            for identifier in identifiers:
                components[identifier][3] = start
                start += 10 ** width
        metadata = torch.tensor(components, device=logits.device, dtype=torch.long)
        request_metadata = torch.tensor(request_rows, device=logits.device, dtype=torch.long)
        slot_metadata = torch.tensor(slots, device=logits.device, dtype=torch.long)
        if logits.device not in self._digit_ids:
            self._digit_ids[logits.device] = torch.tensor(self.catalog.digit_ids, device=logits.device)
        digit_ids = self._digit_ids[logits.device]
        grouped, score_parts = {}, []
        for width, identifiers in widths.items():
            if not identifiers:
                continue
            indices = torch.tensor(identifiers, device=logits.device, dtype=torch.long)
            grouped[width] = indices
            local = metadata[indices]
            digits = logits[local[:, 4, None, None], local[:, 5:5 + width, None], digit_ids].float()
            choices, places = _enumeration(width).on(logits.device)
            # Keep the original contiguous last-dimension Torch sum: changing
            # its FP32 association can change the chosen path at a score tie.
            scores = digits[:, places[None, :], choices].sum(-1)
            score_parts.append(scores.flatten())
        scores = torch.cat(score_parts)
        return numeric_paths(logits, scores, metadata, request_metadata, slot_metadata, digit_ids, grouped,
                             torch.tensor(factor_requests, device=logits.device, dtype=torch.long),
                             torch.tensor(date_requests, device=logits.device, dtype=torch.long))
