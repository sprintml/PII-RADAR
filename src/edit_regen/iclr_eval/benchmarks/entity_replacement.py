# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

import difflib
import unicodedata
from .selection_tokens import source_tokens

def substantive(char):
    return unicodedata.category(char)[0] in 'LNM'

def lexical_tokens(text, language=None):
    return [(a, b) for a, b in source_tokens(text, language) if any((unicodedata.category(c)[0] in 'LN' for c in text[a:b]))]

def normalized(text, offset=0):
    """Compatibility/case/format-insensitive content and its original offsets."""
    chars, positions = ([], [])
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
    return (''.join(chars), positions)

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
            inserted = {p for item in target_mapping[c:d] for p in item}
            for source_index, target_index in ((a - 1, c - 1), (a, d)):
                if not (0 <= source_index < len(mapping) and 0 <= target_index < len(target_mapping)):
                    continue
                neighbor = target_mapping[target_index]
                if any((any((x <= p < y for p in inserted)) and any((x <= p < y for p in neighbor)) for x, y in target_tokens)):
                    changed.update(mapping[source_index])
    return changed
