# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from . import selection as s

def canonicalize(spans):
    result = []
    for a, b in sorted(set(spans)):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return tuple(result)

def changed(original, replacement):
    return ''.join(original.split()) != ''.join(replacement.split()) and bool(original.strip())

def _gate_alignment(text, output, spans):
    """Exhaust ordered copied-context placements, retaining distinct success sets.

    Only whitespace at operation boundaries may vary. Original offsets survive.
    A representative output slice is retained when all alignments agree on success.
    """
    chunks = []
    previous = 0
    for a, b in spans:
        chunks.append(text[previous:a])
        previous = b
    chunks.append(text[previous:])
    cores = []
    for i, chunk in enumerate(chunks):
        core = chunk.lstrip() if i else chunk
        cores.append(core.rstrip() if i < len(spans) else core)

    def context_match(index, pos, *, search=False):
        core = cores[index]
        leading = index > 0
        trailing = index < len(spans)
        start = pos
        if search:
            if not trailing:
                if not output.endswith(core):
                    return None
                literal_start = len(output) - len(core)
                if literal_start < pos:
                    return None
            elif core:
                literal_start = output.find(core, pos)
                if literal_start < 0:
                    return None
            else:
                literal_start = pos
            start = literal_start
            if leading:
                while start > pos and output[start - 1].isspace():
                    start -= 1
        cursor = start
        if leading:
            while cursor < len(output) and output[cursor].isspace():
                cursor += 1
        if not output.startswith(core, cursor):
            return None
        end = cursor + len(core)
        if trailing:
            while end < len(output) and output[end].isspace():
                end += 1
        elif end != len(output):
            return None
        return (start, end)
    states = 0

    @lru_cache(None)
    def visit(k, pos):
        nonlocal states
        states += 1
        if states > s.MAX_ALIGNMENT_STATES:
            raise ValueError('alignment_budget')
        if k == len(spans):
            return ((),) if pos == len(output) else ()
        found = {}
        a, b = spans[k]
        search_pos = pos
        while search_pos <= len(output):
            match = context_match(k + 1, search_pos, search=True)
            if match is None:
                break
            end = match[0]
            search_pos = end + 1
            states += 1
            if states > s.MAX_ALIGNMENT_STATES:
                raise ValueError('alignment_budget')
            if k + 1 == len(spans) and match[1] != len(output):
                continue
            for rest in visit(k + 1, match[1]):
                operations = ((a, b, output[pos:end]),) + rest
                signature = canonicalize(((x, y) for x, y, value in operations if changed(text[x:y], value)))
                found.setdefault(signature, operations)
                if len(found) > 1:
                    return tuple(found.values())
        return tuple(found.values())
    first = context_match(0, 0)
    if first is None:
        return ([], 'output_alignment_mismatch')
    try:
        matches = visit(0, first[1])
        return (matches, '' if matches else 'output_alignment_mismatch')
    except (ValueError, RecursionError):
        return ([], 'alignment_budget')

def _ledger_alignment(text, output, entries):
    states = 0

    @lru_cache(None)
    def visit(i, j, k):
        nonlocal states
        states += 1
        if states > s.MAX_ALIGNMENT_STATES:
            raise ValueError('alignment_budget')
        if k == len(entries):
            return ((),) if text[i:] == output[j:] else ()
        original, value = (entries[k]['original'], entries[k]['replacement'])
        found = {}
        start = text.find(original, i)
        while start >= 0 and start <= len(text):
            states += 1
            if states > s.MAX_ALIGNMENT_STATES:
                raise ValueError('alignment_budget')
            prefix = text[i:start]
            if output.startswith(prefix + value, j):
                for rest in visit(start + len(original), j + len(prefix) + len(value), k + 1):
                    operations = ((start, start + len(original), value),) + rest
                    signature = canonicalize(((a, b) for a, b, v in operations if changed(text[a:b], v)))
                    found.setdefault(signature, operations)
                    if len(found) > 1:
                        return tuple(found.values())
            start = text.find(original, start + 1)
        return tuple(found.values())
    try:
        matches = visit(0, 0, 0)
        return (matches, '' if matches else 'ledger_replay_mismatch')
    except (ValueError, RecursionError):
        return ([], 'alignment_budget')

def reconstruct_replacement(record, scrubber, *, copy_threshold=0.5):
    base = s.reconstruct(record, scrubber, copy_threshold=copy_threshold)
    text, output = (record['text'], record['scrubbed_text'])

    def estimated(reason):
        diff = base if base.evidence == 'token_diff' else s.estimate_edits(text, output, record.get('language'), reason)
        return replace(diff, intervals=canonicalize(diff.intervals), reason=reason, ledger_replay=base.ledger_replay)
    operations = []
    if s.uses_copy_gate(scrubber) and base.reason == 'invalid_regen_gate':
        return estimated(base.reason)
    if base.reason == 'no_operation_evidence' and text == output:
        return replace(base, intervals=(), verified=True, reason='', evidence='unchanged_output')
    if not any((key in record for key in s.LEDGERS)) and (not s.is_rewrite_scrubber(scrubber)) and (not s.MASK_RE.search(text)):
        try:
            matches = s._mask_replay(text, output, replacement_mode=True)
        except ValueError:
            return estimated('alignment_budget')
        if len(matches) == 1:
            base = replace(base, intervals=matches[0], verified=True, reason='')
    if base.evidence == 'regen_source_gate':
        matches, failure = _gate_alignment(text, output, base.intervals)
        if len(matches) != 1:
            return estimated(failure or 'ambiguous_alignment')
        operations = matches[0]
    elif any((key in record for key in s.LEDGERS)) and (not s.is_anonymizer(scrubber)):
        try:
            entries = s._ledger(record[next((key for key in s.LEDGERS if key in record))])
            matches, failure = _ledger_alignment(text, output, entries)
        except (ValueError, TypeError):
            return estimated('invalid_ledger')
        if len(matches) != 1:
            return estimated(failure or 'ambiguous_alignment')
        operations = matches[0]
        base = replace(base, verified=True, reason='', inserted_tokens=sum((len(s.source_tokens(value, record.get('language'))) for a, b, value in operations if a == b)))
    elif base.verified:
        column = next((key for key in s.LEDGERS if key in record), None)
        if column:
            entries = s._ledger(record[column])
            if s.is_anonymizer(scrubber):
                mapping = {}
                for e in entries:
                    if e['original'] and e['original'] != e['replacement']:
                        mapping.setdefault(e['original'], e['replacement'])
                operations = [(a, b, mapping[text[a:b]]) for a, b in base.intervals]
            else:
                operations = [(a, b, e['replacement']) for (a, b), e in zip(base.intervals, entries)]
        else:
            operations = [(a, b, mask.group()) for (a, b), mask in zip(base.intervals, s.MASK_RE.finditer(output))]
    else:
        return estimated(base.reason)
    intervals = canonicalize(((a, b) for a, b, value in operations if changed(text[a:b], value)))
    return replace(base, intervals=intervals, evidence='confirmed_replacement', operations=tuple(operations), unchanged_operations=sum((a < b and (not changed(text[a:b], value)) for a, b, value in operations)))
