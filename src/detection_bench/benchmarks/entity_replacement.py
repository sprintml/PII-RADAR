"""Output-confirmed entity replacement, weighted by original lexical content.

Edit reconstruction is annotation-blind. Gold is read only when allocating credit.
"""
from __future__ import annotations

import difflib
import unicodedata

from .gold_anchor import anchor_record
from .selection_tokens import source_tokens

POLICY = 'entity_replacement_v1'


def substantive(char):
    return unicodedata.category(char)[0] in 'LNM'


def lexical_tokens(text, language=None):
    return [(a, b) for a, b in source_tokens(text, language)
            if any(unicodedata.category(c)[0] in 'LN' for c in text[a:b])]


def normalized(text, offset=0):
    """Compatibility/case/format-insensitive content and its original offsets."""
    chars, positions = [], []
    i = 0
    while i < len(text):
        j = i + 1
        while j < len(text) and unicodedata.category(text[j]).startswith('M'):
            j += 1
        value = unicodedata.normalize('NFKD', text[i:j]).casefold()
        for c in value:
            if substantive(c):
                chars.append(c)
                positions.append(tuple(range(offset + i, offset + j)))
        i = j
    return ''.join(chars), positions


def changed_positions(source, target, offset=0):
    """Find actual source changes, retaining equal portions of broad operations."""
    left, mapping = normalized(source, offset)
    right, target_mapping = normalized(target)
    changed = set()
    if left == right:
        return changed
    target_tokens = lexical_tokens(target)
    for tag, a, b, c, d in difflib.SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if tag in ('replace', 'delete'):
            for positions in mapping[a:b]:
                changed.update(positions)
        elif tag == 'insert':
            # A letter inserted inside a retained lexical token changes that
            # source token. A separately inserted word has no source credit.
            inserted = {p for item in target_mapping[c:d] for p in item}
            for source_index, target_index in ((a - 1, c - 1), (a, d)):
                if not (0 <= source_index < len(mapping) and 0 <= target_index < len(target_mapping)):
                    continue
                neighbor = target_mapping[target_index]
                if any(any(x <= p < y for p in inserted) and any(x <= p < y for p in neighbor)
                       for x, y in target_tokens):
                    changed.update(mapping[source_index])
    return changed


def edit_positions(record, evidence, *, uniform=False):
    text, output = record['text'], record['scrubbed_text']
    changed = set()
    if evidence.verified and evidence.operations and not uniform:
        from .selection import MASK_RE
        for a, b, value in evidence.operations:
            if MASK_RE.fullmatch(value):
                changed.update(i for i in range(a, b) if substantive(text[i]))
            else:
                changed.update(changed_positions(text[a:b], value, a))
        return changed
    # Use lexical anchors to bound character alignment on long documents. This
    # fallback uses only source/output, never annotation boundaries or values.
    language = record.get('language')
    left, right = lexical_tokens(text, language), lexical_tokens(output, language)
    matcher = difflib.SequenceMatcher(None,
        [normalized(text[a:b])[0] for a, b in left],
        [normalized(output[a:b])[0] for a, b in right], autojunk=False)
    for tag, i, j, k, l in matcher.get_opcodes():
        if tag in ('replace', 'delete'):
            a, b = left[i][0], left[j - 1][1]
            target = output[right[k][0]:right[l - 1][1]] if k < l else ''
            changed.update(changed_positions(text[a:b], target, a))
    return changed


def record_counts(record, benchmark, kinds, evidence, *, uniform=False):
    anchored, _ = anchor_record(record, benchmark)
    text = record['text']
    tokens = lexical_tokens(text, record.get('language'))
    changed = edit_positions(record, evidence, uniform=uniform)
    gold, ignored = set(), set()
    for span in anchored.get('spans', []):
        a, b = int(span['start']), int(span['end'])
        if kinds is None or span['label'] in kinds:
            gold.add((a, b, span['label']))
        else:
            ignored.update(range(a, b))
    for span in anchored.get('ignore_spans', []):
        ignored.update(range(int(span['start']), int(span['end'])))
    counts = {f'{level}_{key}': 0 for level in ('span', 'token', 'char') for key in ('tp', 'fp', 'fn')}
    protected = set(ignored)
    for a, b, _ in sorted(gold):
        positions = {i for i in range(a, b) if substantive(text[i])}
        protected.update(range(a, b))
        hit = bool(positions & changed)
        weights = {'span': 1, 'token': sum(x < b and y > a for x, y in tokens), 'char': len(positions)}
        for level, weight in weights.items():
            counts[f'{level}_{"tp" if hit else "fn"}'] += weight
    previous_fp = False
    for a, b in tokens:
        positions = {i for i in range(a, b) if substantive(text[i])}
        clean = positions - protected
        fp = bool(clean & changed)
        if fp:
            counts['token_fp'] += 1
            counts['char_fp'] += len(clean)
            if not previous_fp:
                counts['span_fp'] += 1
        previous_fp = fp and not bool(positions & protected)
    counts.update(gold_spans=len(gold), span_full=counts['span_tp'], span_overlap=counts['span_tp'],
                  inserted_tokens=evidence.inserted_tokens)
    return counts
