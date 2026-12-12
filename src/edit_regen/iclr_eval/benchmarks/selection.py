# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping, Sequence
import difflib
import hashlib
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from ..common.scrubber_names import is_anonymizer, is_rewrite_scrubber
from .gold_label import relabel_record
from .selection_tokens import source_tokens
MASK_RE = re.compile('\\[MASKED_[A-Z_]+\\]')
LEDGERS = ('anonymizer_replacements', 'regen_replacements', 'openpipe_replacements', 'faker_replacements', 'llm_replacements')
MAX_ALIGNMENT_STATES = 20000
MASK_COVERAGE_COPY_THRESHOLD = 0.7

@dataclass(frozen=True)
class Selection:
    intervals: tuple[Span, ...]
    evidence: str
    verified: bool
    reason: str = ''
    inserted_tokens: int = 0
    ledger_replay: str = ''
    operations: tuple[tuple[int, int, str], ...] = ()
    unchanged_operations: int = 0

def uses_copy_gate(scrubber: str) -> bool:
    """Whether `reconstruct` may consult `copy_threshold` for this scrubber's records."""
    return scrubber == 'regen' or scrubber.startswith('regen_')

def _positions(spans: Sequence[Span], length: int) -> set[int]:
    result: set[int] = set()
    for start, end in spans:
        if not 0 <= start < end <= length:
            raise ValueError(f'Invalid selection/gold interval {(start, end)} for length {length}')
        result.update(range(start, end))
    return result

def _ledger(raw: object) -> list[dict[str, str]]:
    entries = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(entries, list):
        raise ValueError('Ledger is not a list')
    if any((not isinstance(e, dict) or not isinstance(e.get('original'), str) or (not isinstance(e.get('replacement'), str)) for e in entries)):
        raise ValueError('Malformed ledger entry')
    return entries

def _anonymizer_replay(text: str, output: str, entries: list[dict[str, str]]) -> Selection | None:
    replacements = {}
    for entry in entries:
        original, replacement = (entry['original'], entry['replacement'])
        if original and original != replacement and (original not in replacements):
            replacements[original] = replacement
    spans = []

    def substitute(match: re.Match[str]) -> str:
        spans.append(match.span())
        return replacements[match.group()]
    pattern = '|'.join((re.escape(s) for s in sorted(replacements, key=len, reverse=True)))
    replayed = re.sub(pattern, substitute, text) if pattern else text
    return Selection(tuple(spans), 'anonymizer_replay', True) if replayed == output else None

def _ordered_replay(text: str, output: str, entries: list[dict[str, str]]) -> tuple[list[tuple[Span, ...]], str]:
    """Find at most two ledger placements consistent with the entire output, preserving occurrence order."""
    if any((not e['original'] for e in entries)):
        return ([], 'empty_ledger_original')
    states = 0

    @lru_cache(maxsize=None)
    def visit(i: int, j: int, k: int) -> tuple[tuple[Span, ...], ...]:
        nonlocal states
        states += 1
        if states > MAX_ALIGNMENT_STATES:
            raise ValueError('alignment_budget')
        if k == len(entries):
            return ((),) if text[i:] == output[j:] else ()
        original, replacement = (entries[k]['original'], entries[k]['replacement'])
        found = []
        start = text.find(original, i)
        while start >= 0:
            prefix = text[i:start]
            if output.startswith(prefix + replacement, j):
                for rest in visit(start + len(original), j + len(prefix) + len(replacement), k + 1):
                    found.append(((start, start + len(original)), *rest))
                    if len(found) == 2:
                        return tuple(found)
            start = text.find(original, start + 1)
        return tuple(found)
    try:
        return (list(visit(0, 0, 0)), '')
    except (ValueError, RecursionError):
        return ([], 'alignment_budget')

def _mask_replay(text: str, output: str, *, replacement_mode: bool=False) -> list[tuple[Span, ...]]:
    """Literal chunks around placeholders must identify a unique placement, not just the first match."""
    chunks = MASK_RE.split(output)
    if len(chunks) == 1:
        return [()] if text == output else []
    if not text.startswith(chunks[0]):
        return []
    states = 0

    @lru_cache(maxsize=None)
    def visit(start: int, index: int) -> tuple[tuple[Span, ...], ...]:
        nonlocal states
        states += 1
        if states > MAX_ALIGNMENT_STATES:
            raise ValueError('alignment_budget')
        literal = chunks[index]
        last = index == len(chunks) - 1
        if last:
            end = len(text) - len(literal)
            return (((start, end),),) if end > start and text.endswith(literal) else ()
        found = {}
        end = text.find(literal, start + 1)
        while end >= 0:
            for rest in visit(end + len(literal), index + 1):
                spans = ((start, end), *rest)
                if replacement_mode:
                    from .replacement import canonicalize
                    signature = canonicalize(((a, b) for a, b in spans if text[a:b].strip()))
                else:
                    signature = spans
                found.setdefault(signature, spans)
                if len(found) == 2:
                    return tuple(found.values())
            end = text.find(literal, end + 1)
        return tuple(found.values())
    try:
        return list(visit(len(chunks[0]), 1))
    except (ValueError, RecursionError):
        if replacement_mode:
            raise ValueError('alignment_budget')
        return []

def estimate_edits(text: str, output: str, language: object, reason: str) -> Selection:
    source = source_tokens(text, language)
    target = source_tokens(output, language)
    matcher = difflib.SequenceMatcher(None, [text[a:b] for a, b in source], [output[a:b] for a, b in target], autojunk=False)
    spans, inserted = ([], 0)
    for tag, i, end, j, stop in matcher.get_opcodes():
        if tag in {'replace', 'delete'}:
            spans.append((source[i][0], source[end - 1][1]))
        elif tag == 'insert':
            inserted += stop - j
    return Selection(tuple(spans), 'token_diff', False, reason, inserted)

def reconstruct(record: Mapping, scrubber: str, *, copy_threshold: float | None=None, mode: str='selection', scoring_policy: str='exact_interval') -> Selection:
    """Resolve evidence without consulting spans, kinds, identifiers or any gold-derived values."""
    masking = scoring_policy == 'mask_coverage'
    if copy_threshold is None:
        copy_threshold = MASK_COVERAGE_COPY_THRESHOLD if masking else 0.5
    if masking and mode != 'selection':
        raise ValueError('Mask coverage requires selection mode')
    if scrubber.endswith('_masked') and 'masked_spans' in record:
        from .edit_masks import apply_masks
        text, output = (record.get('text'), record.get('scrubbed_text'))
        raw = record['masked_spans']
        if not isinstance(text, str) or not isinstance(output, str) or (not isinstance(raw, list)) or any((not isinstance(span, (list, tuple)) or len(span) != 2 or any((type(edge) is not int for edge in span)) for span in raw)):
            raise ValueError('invalid_masked_spans')
        intervals = tuple(map(tuple, raw))
        if apply_masks(text, intervals) != output:
            raise ValueError('masked_spans_replay_mismatch')
        evidence = record.get('mask_evidence', 'estimated_alignment')
        reason = record.get('mask_reason', 'missing_mask_provenance')
        inserted = record.get('mask_inserted_tokens', 0)
        if evidence not in ('verified_replay', 'unchanged_output', 'estimated_alignment') or not isinstance(reason, str) or type(inserted) is not int or (inserted < 0) or (evidence == 'unchanged_output' and intervals):
            raise ValueError('invalid_mask_provenance')
        return Selection(intervals, 'rewriter_masks:' + evidence, evidence in ('verified_replay', 'unchanged_output'), reason, inserted_tokens=inserted)
    if masking and is_rewrite_scrubber(scrubber) and (not uses_copy_gate(scrubber)):
        from .edit_masks import mask_record
        masked, edits = mask_record(record, scrubber)
        return Selection(tuple(map(tuple, masked['masked_spans'])), 'rewriter_masks:' + edits.evidence, edits.evidence in ('verified_replay', 'unchanged_output'), edits.reason, inserted_tokens=edits.inserted_tokens)
    if masking and uses_copy_gate(scrubber) and (record.get('regen_copy_probabilities') in (None, '')):
        return Selection((), 'unavailable', False, 'missing_regen_gate')

    def unavailable(reason):
        return Selection((), 'unavailable', False, reason) if masking else estimate_edits(text, output, record.get('language'), reason)
    if mode == 'replacement':
        from .replacement import reconstruct_replacement
        return reconstruct_replacement(record, scrubber, copy_threshold=copy_threshold)
    if mode != 'selection':
        raise ValueError('Unknown evaluation mode')
    text, output = (record.get('text'), record.get('scrubbed_text'))
    if masking and uses_copy_gate(scrubber):
        output = text
    if not isinstance(text, str) or not isinstance(output, str):
        raise ValueError('missing_text_or_output')
    raw_gate = record.get('regen_copy_probabilities')
    if uses_copy_gate(scrubber) and raw_gate is not None and (raw_gate != ''):
        from .copy_thresholds import check_threshold, gated_detections
        check_threshold(copy_threshold)
        try:
            gate = json.loads(raw_gate) if isinstance(raw_gate, str) else raw_gate
            if not isinstance(gate, list):
                raise ValueError('gate_not_list')
            previous_start = -1
            for triple in gate:
                if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                    raise ValueError('invalid_gate_triple')
                start, end, probability = triple
                if type(start) is not int or type(end) is not int or (not 0 <= start <= end <= len(text)) or (start < previous_start) or (type(probability) not in (int, float)) or (not math.isfinite(probability)) or (not 0 <= probability <= 1):
                    raise ValueError('invalid_gate_value')
                previous_start = start
            detections = gated_detections(text, gate, copy_threshold)
        except (ValueError, TypeError):
            return unavailable('invalid_regen_gate')
        if masking:
            return Selection(tuple(((d.start, d.end) for d in detections)), 'regen_source_gate', True)
        replay = 'missing_ledger'
        if 'regen_replacements' in record:
            try:
                matches, failure = _ordered_replay(text, output, _ledger(record['regen_replacements']))
                replay = failure or ('exact' if len(matches) == 1 else 'ambiguous_ledger' if matches else 'ledger_replay_mismatch')
            except (ValueError, TypeError, KeyError):
                replay = 'invalid_ledger'
        return Selection(tuple(((d.start, d.end) for d in detections)), 'regen_source_gate', True, ledger_replay=replay)
    reason = 'no_operation_evidence'
    try:
        column = next((key for key in LEDGERS if key in record), None)
        if column:
            entries = _ledger(record[column])
            if is_anonymizer(scrubber):
                result = _anonymizer_replay(text, output, entries)
                if result is not None:
                    return result
            if not is_anonymizer(scrubber):
                matches, failure = _ordered_replay(text, output, entries)
                if len(matches) == 1:
                    return Selection(matches[0], 'ordered_ledger_replay', True)
                reason = failure or ('ambiguous_ledger' if matches else 'ledger_replay_mismatch')
            else:
                reason = 'ledger_replay_mismatch'
        elif not is_rewrite_scrubber(scrubber):
            if text == output:
                return Selection((), 'unchanged_masker', True)
            if MASK_RE.search(text):
                return unavailable('source_contains_placeholders')
            matches = _mask_replay(text, output)
            if len(matches) == 1:
                return Selection(matches[0], 'placeholder_replay', True)
            reason = 'ambiguous_masks' if matches else 'mask_replay_mismatch'
    except (ValueError, TypeError, KeyError, IndexError) as error:
        reason = f'invalid_evidence:{type(error).__name__}'
    return unavailable(reason)

def record_fingerprint(record: Mapping, benchmark: str, *, normalize: bool=True) -> str:
    """Identify original annotations, normalizing only their derived evaluation labels."""
    if normalize:
        record, _ = relabel_record(record, benchmark)
    return hashlib.sha256(json.dumps([record.get('text'), record.get('spans'), record.get('ignore_spans'), record.get('language')], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
