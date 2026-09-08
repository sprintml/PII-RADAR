"""Differentiable score margins on known profile value positions."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from src.edit_regen.data.contracts import (
    PROFILE_TOKEN_ROLE_KEY, PROFILE_TOKEN_ROLE_VALUE, TEN_M_IDENTIFIER_FIELDS,
    grammar_for_keys,
)
from .catalog import TokenAlternatives, TokenShapeCatalog
from .semantics import SEMANTIC_FIELDS, rule_name, semantic_valid
from .search import best_luhn_paths, semantic_paths
from .targets import PreparedFormatTargets, prepare_format_targets
from .reachability import semantic_redundant
from .product_search import ProductBatchSearch, ProductRequest
from .numeric_search import NumericBatchSearch, NumericRequest


STAT_COLUMNS = (
    "loss_sum", "eligible", "present", "missing", "invalid_target",
    "unsupported_layout", "unsupported_encoding", "incomplete_span",
    "no_invalid_candidate",
)


@dataclass(frozen=True)
class FormatLossResult:
    loss: Tensor
    stats: Tensor
    rule_keys: tuple[tuple[str, str], ...]
    profile_count: int


@dataclass
class _FieldSpan:
    field: str
    shape_index: int
    semantic_index: int | None
    row: int
    positions: tuple[int, ...]
    alternatives: tuple[TokenAlternatives, ...]
    fragments: tuple[tuple[str, ...], ...]
    target: str
    start: int = 0
    stop: int = 0


@torch.no_grad()
def best_shape_paths(
    logits: Tensor,
    alternatives: Sequence[TokenAlternatives],
    catalog: TokenShapeCatalog,
) -> tuple[Tensor, Tensor | None]:
    """Single-field wrapper around the batched full-vocabulary search."""
    from .shape_search import best_batched_shape_paths

    if logits.ndim != 2 or len(alternatives) != logits.shape[0] or not alternatives:
        raise ValueError("Shape candidates must align with nonempty token logits")
    positions = torch.arange(logits.shape[0], device=logits.device)
    zeros = torch.zeros_like(positions)
    valid, invalid, exists = best_batched_shape_paths(
        logits.unsqueeze(0), zeros, positions, alternatives, zeros, 1, catalog,
    )
    return valid, invalid if bool(exists[0]) else None


def shape_margin(logits, alternatives, catalog, margin) -> tuple[Tensor, bool]:
    """Standalone differentiable shape loss, useful for small-domain checks."""
    valid_ids, invalid_ids = best_shape_paths(logits, alternatives, catalog)
    if invalid_ids is None:
        return logits[0, valid_ids[0]].float() * 0.0, True
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    positive = logits.gather(-1, valid_ids[:, None]).to(dtype).sum()
    negative = logits.gather(-1, invalid_ids[:, None]).to(dtype).sum()
    return (margin + negative - positive).relu(), False


class FormatLossComputer:
    """Compute all report-identifier losses without changing cached datasets."""

    def __init__(self, tokenizer, field_names: Sequence[str], margin: float):
        self.margin = float(margin)
        if not math.isfinite(self.margin) or self.margin <= 0:
            raise ValueError("format_margin must be finite and positive")
        self.field_names = tuple(field_names)
        if len(set(self.field_names)) != len(self.field_names):
            raise ValueError("Format field names must be unique")
        # The framing below strips serialization bytes off value tokens, so it
        # has to know the grammar these field names render under.
        self.grammar = grammar_for_keys(self.field_names)
        self.catalog = TokenShapeCatalog(tokenizer)
        self.fields = tuple(field for field in TEN_M_IDENTIFIER_FIELDS if field in self.field_names)
        self.rule_keys = tuple(
            key for field in self.fields
            for key in (((field, "shape"), (field, rule_name(field)))
                        if field in SEMANTIC_FIELDS else ((field, "shape"),))
        )
        self._rule_indices = {key: index for index, key in enumerate(self.rule_keys)}
        if not self.fields:
            raise ValueError("Format verification requires at least one report identifier field")
        self._fragment_cache: OrderedDict[tuple, tuple[tuple[str, ...], ...]] = OrderedDict()
        self._trimmed_domains: dict[tuple[int, int, int], tuple[str, ...]] = {}
        self._candidate_layouts: OrderedDict[tuple, tuple] = OrderedDict()
        self._product_search = ProductBatchSearch(self.catalog)
        self._numeric_search = NumericBatchSearch(self.catalog)

    def _align(self, logits, labels, roles, fields, attention, prepared_targets=None):
        if not isinstance(logits, Tensor) or logits.ndim != 3:
            raise ValueError("Format logits must have shape [batch, prefix + sequence, vocabulary]")
        if not isinstance(labels, Tensor) or labels.ndim != 2 or labels.shape[0] == 0:
            raise ValueError("Format labels must have nonempty shape [batch, sequence]")
        if logits.shape[0] != labels.shape[0] or logits.shape[-1] < self.catalog.vocab_size:
            raise ValueError("Format logits do not match the batch or tokenizer vocabulary")
        for value, name in ((roles, "profile_token_roles"), (fields, "profile_field_ids")):
            if not isinstance(value, Tensor) or value.shape != labels.shape:
                raise ValueError(f"{name} must match format labels")
        if attention is not None and (not isinstance(attention, Tensor) or attention.shape != labels.shape):
            raise ValueError("Format attention_mask must match labels")
        if prepared_targets is None:
            prepared_targets = prepare_format_targets(
                labels, roles, fields, attention, field_names=self.field_names,
            )
        if not isinstance(prepared_targets, PreparedFormatTargets):
            raise ValueError("prepared_targets must be PreparedFormatTargets")
        if prepared_targets.batch_shape != tuple(labels.shape) or prepared_targets.field_names != self.field_names:
            raise ValueError("Prepared format targets do not match the batch or field schema")
        if prepared_targets.max_token_id >= logits.shape[-1]:
            raise ValueError("Format labels contain an unknown token ID")
        width = prepared_targets.width
        prefix = logits.shape[1] - width
        if width <= 0 or prefix <= 0:
            raise ValueError("Format logits require a profile prefix and target canvas")
        return logits[:, prefix - 1:prefix - 1 + width], prepared_targets.rows

    def _text(self, token_id: int) -> str | None:
        return self.catalog.texts[token_id] if 0 <= token_id < self.catalog.vocab_size else None

    def _framing(self, labels, roles, fields, positions, field_id):
        """Remove only known serialization bytes attached to value tokens."""
        first, last = positions[0], positions[-1]
        left = right = 0
        keys = [i for i in range(first) if roles[i] == PROFILE_TOKEN_ROLE_KEY and fields[i] == field_id]
        if keys:
            pieces = [self._text(i) for i in labels[keys[0]:first + 1]]
            if any(piece is None for piece in pieces):
                return None
            context = "".join(pieces)
            marker = self.field_names[field_id] + self.grammar.pair
            marker_start = context.rfind(marker)
            if marker_start < 0:
                return None
            left = marker_start + len(marker) - sum(map(len, pieces[:-1]))
            if not 0 <= left < len(pieces[-1]):
                return None
        following = [i for i in range(last + 1, len(labels)) if roles[i] == PROFILE_TOKEN_ROLE_KEY]
        if following:
            next_id = fields[following[0]]
            next_keys = [i for i in following if fields[i] == next_id]
            pieces = [self._text(i) for i in labels[last:next_keys[-1] + 1]]
            if any(piece is None for piece in pieces):
                return None
            marker_start = "".join(pieces).rfind(
                self.grammar.field + self.field_names[next_id]
            )
            if marker_start < 0:
                return None
            right = max(0, len(pieces[0]) - marker_start)
        return left, right

    def _fragments(self, alternatives, left, right):
        # Group objects are stable for this catalog. Cache by their identities,
        # avoiding repeated traversal/hashing of thousands of BPE alternatives.
        key = (tuple(id(domain) for domain in alternatives), left, right)
        if key in self._fragment_cache:
            self._fragment_cache.move_to_end(key)
            return self._fragment_cache[key]
        domains = []
        for i, candidates in enumerate(alternatives):
            lo = left if i == 0 else 0
            hi = right if i == len(alternatives) - 1 else 0
            if not lo and not hi:
                domains.append(candidates.texts)
                continue
            trim_key = id(candidates), lo, hi
            if trim_key not in self._trimmed_domains:
                self._trimmed_domains[trim_key] = tuple(text[lo:len(text) - hi] for text in candidates.texts)
            domains.append(self._trimmed_domains[trim_key])
        fragments = tuple(domains)
        self._fragment_cache[key] = fragments
        if len(self._fragment_cache) > 1024:
            self._fragment_cache.popitem(last=False)
        return fragments

    def compute(
        self, logits, labels, profile_token_roles, profile_field_ids,
        attention_mask=None, *, prepared_targets: PreparedFormatTargets | None = None,
    ) -> FormatLossResult:
        target_logits, rows = self._align(
            logits, labels, profile_token_roles, profile_field_ids, attention_mask,
            prepared_targets,
        )
        zero = target_logits[0, 0, 0].float() * 0.0
        counts = [[0] * (len(STAT_COLUMNS) - 1) for _ in self.rule_keys]
        # All discrete searches use detached logits. Collect selected coordinates
        # and gather once at the end: otherwise every field creates a separate
        # enormous dense vocabulary gradient/scatter through the model logits.
        terms: list[tuple[int, int, Tensor, Tensor, Tensor]] = []
        spans: list[_FieldSpan] = []

        def count(indices, reason):
            column = STAT_COLUMNS.index(reason) - 1
            for index in indices:
                counts[index][column] += 1

        for row_index, (row_labels, roles, fields, incomplete) in enumerate(rows):
            for field in self.fields:
                field_id = self.field_names.index(field)
                shape_index = self._rule_indices[field, "shape"]
                indices = [shape_index]
                if field in SEMANTIC_FIELDS:
                    indices.append(self._rule_indices[field, rule_name(field)])
                positions = [i for i, (role, identity) in enumerate(zip(roles, fields)) if role == PROFILE_TOKEN_ROLE_VALUE and identity == field_id]
                if not positions and field_id not in fields and field_id not in incomplete:
                    count(indices, "missing")
                    continue
                count(indices, "present")
                if field_id in incomplete or not positions or positions != list(range(positions[0], positions[-1] + 1)):
                    count(indices, "incomplete_span")
                    continue
                alternatives = tuple(self.catalog.alternatives(row_labels[i]) for i in positions)
                if any(item is None for item in alternatives):
                    count(indices, "unsupported_encoding")
                    continue
                framing = self._framing(row_labels, roles, fields, positions, field_id)
                if framing is None:
                    count(indices, "incomplete_span")
                    continue
                left, right = framing
                fragments = self._fragments(alternatives, left, right)
                target = "".join(self._text(row_labels[i]) for i in positions)
                target = target[left:len(target) - right]
                spans.append(_FieldSpan(field, shape_index, indices[-1] if len(indices) > 1 else None,
                                        row_index, tuple(positions), alternatives, fragments, target))
        if spans:
            from .shape_search import best_batched_shape_paths

            domains = []
            batch_indices, token_positions, instances = [], [], []
            for index, span in enumerate(spans):
                span.start = len(domains)
                domains.extend(span.alternatives)
                batch_indices.extend([span.row] * len(span.positions))
                token_positions.extend(span.positions)
                instances.extend([index] * len(span.positions))
                span.stop = len(domains)
            batches = torch.tensor(batch_indices, device=logits.device)
            positions = torch.tensor(token_positions, device=logits.device)
            instance_ids = torch.tensor(instances, device=logits.device)
            valid, invalid, has_invalid = best_batched_shape_paths(
                target_logits, batches, positions, domains, instance_ids, len(spans), self.catalog,
            )
            semantic_groups: dict[tuple, list[_FieldSpan]] = {}
            cards: dict[int, list[tuple[_FieldSpan, tuple[int, ...]]]] = {}
            for span, checkable in zip(spans, has_invalid.tolist(), strict=True):
                count([span.shape_index], "eligible")
                if checkable:
                    terms.append((span.shape_index, span.row, positions[span.start:span.stop],
                                  valid[span.start:span.stop], invalid[span.start:span.stop]))
                else:
                    count([span.shape_index], "no_invalid_candidate")
                if span.semantic_index is None:
                    continue
                validity = semantic_valid(span.field, span.target)
                if validity is not True:
                    count([span.semantic_index], "unsupported_layout" if validity is None else "invalid_target")
                    continue
                if semantic_redundant(span.field, span.target, span.fragments):
                    count([span.semantic_index], "eligible")
                    count([span.semantic_index], "no_invalid_candidate")
                    continue
                if span.field == "credit_card_number":
                    digit_positions = tuple(position for position, domain in zip(span.positions, span.fragments, strict=True)
                                            if len(domain[0]) == 1 and "0" <= domain[0] <= "9")
                    cards.setdefault(len(digit_positions), []).append((span, digit_positions))
                else:
                    semantic_groups.setdefault((span.field, id(span.fragments)), []).append(span)
            digit_ids = torch.tensor(self.catalog.digit_ids, device=logits.device)
            for group in cards.values():
                card_positions = torch.tensor([positions for _, positions in group], device=logits.device)
                card_batches = torch.tensor([span.row for span, _ in group], device=logits.device)
                digit_logits = target_logits.detach()[card_batches[:, None, None], card_positions[:, :, None], digit_ids]
                positive, negative = best_luhn_paths(digit_logits)
                positive_ids, negative_ids = digit_ids[positive], digit_ids[negative]
                for row, (span, _) in enumerate(group):
                    count([span.semantic_index], "eligible")
                    terms.append((span.semantic_index, span.row, card_positions[row], positive_ids[row], negative_ids[row]))
            self._batched_semantic_terms(semantic_groups, target_logits, terms, count)
        stats = torch.zeros((len(self.rule_keys), len(STAT_COLUMNS)), dtype=torch.float64, device=logits.device)
        total = zero
        if terms:
            slot_batches, slot_terms = [], []
            for index, (_, row, positions, _, _) in enumerate(terms):
                slot_batches.extend([row] * positions.numel())
                slot_terms.extend([index] * positions.numel())
            batches = torch.tensor(slot_batches, device=logits.device)
            positions = torch.cat([positions for _, _, positions, _, _ in terms])
            token_ids = torch.stack((torch.cat([valid for _, _, _, valid, _ in terms]),
                                     torch.cat([invalid for _, _, _, _, invalid in terms])), -1)
            term_ids = torch.tensor(slot_terms, device=logits.device)
            dtype = torch.float64 if target_logits.dtype == torch.float64 else torch.float32
            selected = target_logits[batches[:, None], positions[:, None], token_ids].to(dtype)
            differences = selected[:, 1] - selected[:, 0]
            score_differences = differences.new_zeros(len(terms)).scatter_add(0, term_ids, differences)
            hinges = (self.margin + score_differences).relu()
            total = hinges.sum()
            indices = torch.tensor([index for index, _, _, _, _ in terms], device=logits.device)
            stats[:, 0].scatter_add_(0, indices, hinges.detach().double())
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("Non-finite format objective")
        if self.rule_keys:
            stats[:, 1:] = torch.tensor(counts, dtype=torch.float64, device=logits.device)
        return FormatLossResult(total / len(rows), stats.detach(), self.rule_keys, len(rows))

    def _batched_semantic_terms(self, groups, logits, terms, count):
        """Search compatible components across different field token layouts."""
        from .search import _ip_hex_masks, _local_masks
        from .semantics import email_marker_spans

        products, numerics = [], []
        for group in groups.values():
            reference = group[0]
            if reference.field in {"email", "mac_address", "cvv"} or (
                reference.field == "ip_address" and ":" in reference.target and "." not in reference.target
            ):
                products.extend(group)
            elif group[0].field in {"ip_address", "card_expiry", "date_of_birth"}:
                numerics.extend(group)
        staged = []
        processed = set()
        if products:
            requests = []
            for span in products:
                if span.field == "ip_address":
                    masks = _ip_hex_masks(span.fragments, tuple(range(len(span.positions))))
                else:
                    markers = email_marker_spans(span.target) if span.field == "email" else ()
                    masks = _local_masks(span.field, span.fragments, markers)
                requests.append(ProductRequest(
                    row=span.row, positions=span.positions,
                    alternatives=span.alternatives, masks=masks.cpu,
                ))
            result = self._product_search.compute(logits, requests)
            processed.update(self._collect_packed_terms(products, result, staged, count))
        if numerics:
            requests = [NumericRequest(
                row=span.row, field=span.field, target=span.target,
                positions=span.positions, alternatives=span.alternatives,
                fragments=span.fragments,
            ) for span in numerics]
            result = self._numeric_search.compute(logits, requests)
            processed.update(self._collect_packed_terms(numerics, result, staged, count))
        # Keep the existing exact search for layouts outside the packed kernels.
        # Reassemble terms in their original order, including mixed fast/fallback
        # groups, to preserve the loss reduction's floating-point ordering.
        ordering = {}
        for group in groups.values():
            for span in group:
                ordering[span.row, span.semantic_index] = len(ordering)
            pending = [span for span in group if id(span) not in processed]
            if pending:
                self._semantic_terms(pending, logits, staged, count)
        staged.sort(key=lambda term: ordering[term[1], term[0]])
        terms.extend(staged)

    @staticmethod
    def _collect_packed_terms(spans, result, terms, count):
        processed = []
        for row, (request_index, exists) in enumerate(zip(result.request_indices, result.exists.tolist(), strict=True)):
            span = spans[request_index]
            processed.append(id(span))
            count([span.semantic_index], "eligible")
            if not exists:
                count([span.semantic_index], "no_invalid_candidate")
                continue
            start, stop = result.offsets[row:row + 2]
            terms.append((span.semantic_index, span.row, result.positions[start:stop],
                          result.valid_ids[start:stop], result.invalid_ids[start:stop]))
        return processed

    def _semantic_terms(self, group, logits, terms, count):
        """Batch identical token-slot languages; retain explicit skip semantics."""
        from .search import semantic_paths_batched

        reference = group[0]
        positions = torch.tensor([span.positions for span in group], device=logits.device)
        batches = torch.tensor([span.row for span in group], device=logits.device)
        owners, token_ids, starts, lengths = self._candidate_layout(reference.alternatives, logits.device)
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        flat_scores = logits.detach()[batches[:, None], positions[:, owners], token_ids].to(dtype)
        scores = flat_scores.split(lengths, dim=1)
        try:
            positive, negative, has_invalid = semantic_paths_batched(
                reference.field, reference.target, reference.fragments, scores,
            )
        except ValueError:
            # The scalar entry point classifies unsupported token/component
            # crossings and propagates unexpected failures instead of hiding them.
            allowed = token_ids.split(lengths)
            for row, span in enumerate(group):
                paths = semantic_paths(span.field, span.target, span.fragments, [score[row] for score in scores])
                if paths.reason not in (None, "no_invalid_candidate"):
                    count([span.semantic_index], paths.reason)
                    continue
                count([span.semantic_index], "eligible")
                if paths.invalid is None:
                    count([span.semantic_index], "no_invalid_candidate")
                    continue
                valid = torch.stack([ids[i] for ids, i in zip(allowed, paths.valid, strict=True)])
                invalid = torch.stack([ids[i] for ids, i in zip(allowed, paths.invalid, strict=True)])
                terms.append((span.semantic_index, span.row, positions[row], valid, invalid))
            return
        valid = token_ids[positive + starts]
        invalid = token_ids[negative + starts]
        for row, (span, exists) in enumerate(zip(group, has_invalid.tolist(), strict=True)):
            count([span.semantic_index], "eligible")
            if not exists:
                count([span.semantic_index], "no_invalid_candidate")
            else:
                terms.append((span.semantic_index, span.row, positions[row], valid[row], invalid[row]))

    def _candidate_layout(self, alternatives, device):
        """Pack all candidate IDs for a semantic group into one logits gather."""
        key = tuple(id(domain) for domain in alternatives), device
        if key in self._candidate_layouts:
            self._candidate_layouts.move_to_end(key)
            return self._candidate_layouts[key]
        lengths = tuple(len(domain.ids) for domain in alternatives)
        starts, offset = [], 0
        for length in lengths:
            starts.append(offset)
            offset += length
        # Reuse device-resident token domains even when surrounding field
        # layouts change. Uploading flattened Python lists of every BPE
        # alternative made cache misses expensive on varied profile batches.
        owners = torch.repeat_interleave(
            torch.tensor(lengths, device=device), output_size=offset,
        )
        ids = torch.cat([self.catalog.ids_on(domain, device) for domain in alternatives])
        layout = (owners, ids, torch.tensor(starts, device=device), lengths)
        self._candidate_layouts[key] = layout
        if len(self._candidate_layouts) > 128:
            self._candidate_layouts.popitem(last=False)
        return layout
