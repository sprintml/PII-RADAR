"""Batch exact product-language competitors across heterogeneous token layouts."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from .catalog import TokenAlternatives, TokenShapeCatalog


@dataclass(frozen=True)
class ProductRequest:
    row: int
    positions: tuple[int, ...]
    alternatives: tuple[TokenAlternatives, ...]
    masks: tuple[Tensor, ...]


@dataclass(frozen=True)
class ProductBatchResult:
    positions: Tensor
    valid_ids: Tensor
    invalid_ids: Tensor
    exists: Tensor
    offsets: tuple[int, ...]
    request_indices: tuple[int, ...]


@dataclass
class _DomainMask:
    # Retain identity-keyed inputs until eviction, preventing object-ID reuse.
    domain: TokenAlternatives
    source_mask: Tensor
    ids: Tensor
    mask: Tensor
    maximum_token: int


class ProductBatchSearch:
    """Reuse domain/mask tables, scanning all requested layouts together.

    Masks describe independent per-slot semantic restrictions inside each
    shape domain. They must contain at least one valid alternative. Candidate
    ties preserve alternative order, and the first tied slot is forced invalid
    when otherwise every slot prefers its valid choice.
    """

    def __init__(self, catalog: TokenShapeCatalog):
        self.catalog = catalog
        self._tables: OrderedDict[tuple[int, int, int, torch.device], _DomainMask] = OrderedDict()

    def _table(self, domain: TokenAlternatives, mask: Tensor, device: torch.device) -> _DomainMask:
        if not isinstance(mask, Tensor) or mask.device.type != "cpu" or mask.dtype != torch.bool:
            raise ValueError("Product masks must be CPU bool tensors")
        if mask.ndim != 1 or mask.numel() != len(domain.ids):
            raise ValueError("Each product mask must match its token alternatives")
        # In-place edits increment the version and must not reuse a stale GPU
        # mask. Inference tensors have no version; do not cache those inputs.
        try:
            version = mask._version
        except RuntimeError:
            version = None
        key = (id(domain), id(mask), version, device)
        if version is not None and key in self._tables:
            self._tables.move_to_end(key)
            return self._tables[key]
        if not domain.ids or min(domain.ids) < 0:
            raise ValueError("Product alternatives require nonempty, nonnegative token IDs")
        if not bool(mask.any()):
            raise ValueError("Product masks require a valid alternative in every slot")
        table = _DomainMask(
            domain, mask, self.catalog.ids_on(domain, device),
            mask.to(device=device).contiguous(), max(domain.ids),
        )
        if version is not None:
            self._tables[key] = table
            if len(self._tables) > 2048:
                self._tables.popitem(last=False)
        return table

    @torch.no_grad()
    def compute(self, logits: Tensor, requests: Sequence[ProductRequest]) -> ProductBatchResult:
        if logits.ndim != 3 or not logits.is_floating_point():
            raise ValueError("Product logits must be floating point [batch, sequence, vocabulary]")
        offsets = [0]
        rows, positions, tables = [], [], []
        for request in requests:
            if (isinstance(request.row, bool) or not isinstance(request.row, int)
                    or not 0 <= request.row < logits.shape[0]):
                raise ValueError("Product request row is outside the logits")
            count = len(request.positions)
            if not count or len(request.alternatives) != count or len(request.masks) != count:
                raise ValueError("Product requests require one domain and mask per nonempty slot")
            for position, domain, mask in zip(request.positions, request.alternatives, request.masks, strict=True):
                if (isinstance(position, bool) or not isinstance(position, int)
                        or not 0 <= position < logits.shape[1]):
                    raise ValueError("Product request position is outside the logits")
                table = self._table(domain, mask, logits.device)
                if table.maximum_token >= logits.shape[-1]:
                    raise ValueError("Product token alternatives are outside the logits vocabulary")
                rows.append(request.row)
                positions.append(position)
                tables.append(table)
            offsets.append(len(positions))
        flat_positions = torch.tensor(positions, device=logits.device, dtype=torch.long)
        if not requests:
            return ProductBatchResult(
                flat_positions, flat_positions.clone(), flat_positions.clone(),
                torch.empty(0, device=logits.device, dtype=torch.bool), (0,), (),
            )
        use_cuda = logits.device.type == "cuda" and logits.dtype in (
            torch.float16, torch.bfloat16, torch.float32,
        )
        if use_cuda:
            try:
                from ._product_kernels import product_winners
            except ImportError:
                use_cuda = False
        if use_cuda:
            metadata = torch.tensor(
                [rows, positions, [table.ids.data_ptr() for table in tables],
                 [table.mask.data_ptr() for table in tables],
                 [table.ids.numel() for table in tables]],
                device=logits.device, dtype=torch.long,
            )
            positive, negative, exists, finite = product_winners(
                logits, metadata, tuple(offsets), max(table.ids.numel() for table in tables),
            )
            if not bool(finite):
                raise FloatingPointError("Non-finite format logits")
        else:
            positive, negative, exists = self._portable(logits, rows, positions, tables, offsets)
        return ProductBatchResult(
            flat_positions, positive, negative, exists, tuple(offsets), tuple(range(len(requests))),
        )

    @staticmethod
    def _portable(logits, rows, positions, tables, offsets):
        from .search import _product_component_batched

        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        positive, negative, exists = [], [], []
        for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
            selected = tables[start:stop]
            scores = tuple(
                logits[row, position].index_select(0, table.ids).to(dtype)[None]
                for row, position, table in zip(rows[start:stop], positions[start:stop], selected, strict=True)
            )
            if not bool(torch.stack([torch.isfinite(score).all() for score in scores]).all()):
                raise FloatingPointError("Non-finite format logits")
            component = _product_component_batched(
                scores, tuple(range(stop - start)), tuple(table.mask for table in selected),
            )
            positive.append(torch.stack([table.ids[index] for table, index in zip(selected, component.paths[0, 0], strict=True)]))
            negative.append(torch.stack([table.ids[index] for table, index in zip(selected, component.paths[0, 1], strict=True)]))
            exists.append(torch.isfinite(component.values[0, 1]))
        return torch.cat(positive), torch.cat(negative), torch.stack(exists)


__all__ = ["ProductRequest", "ProductBatchResult", "ProductBatchSearch"]
