# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import difflib
import unicodedata
from rapidfuzz.distance import Levenshtein
from . import entity_replacement as entity
from .replacement import reconstruct_replacement

@dataclass(frozen=True)
class Edits:
    positions: frozenset[int]
    inserted_tokens: int
    evidence: str
    reason: str = ''

@lru_cache(maxsize=8192)
def _normalized(text):
    return ''.join((c for c in unicodedata.normalize('NFKD', text).casefold() if entity.substantive(c)))

def align(text, output, language=None, method='levenshtein'):
    """Gold-blind token alignment, refined to substantive source characters."""
    if _normalized(text) == _normalized(output):
        return Edits(frozenset(), 0, method)
    left = entity.lexical_tokens(text, language)
    right = entity.lexical_tokens(output, language)
    a = [_normalized(text[x:y]) for x, y in left]
    b = [_normalized(output[x:y]) for x, y in right]
    if method == 'levenshtein':
        codes = Levenshtein.opcodes(a, b)
    elif method == 'sequence_matcher':
        codes = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    else:
        raise ValueError(f'Unknown alignment method: {method}')
    blocks = []
    for tag, i, j, k, l in codes:
        if tag == 'equal':
            blocks.append((tag, i, j, k, l))
        elif blocks and blocks[-1][0] != 'equal':
            _, start, _, target_start, _ = blocks.pop()
            blocks.append(('replace' if j > start else 'insert', start, j, target_start, l))
        else:
            blocks.append((tag, i, j, k, l))
    positions, inserted = (set(), 0)
    for tag, i, j, k, l in blocks:
        if tag in ('replace', 'delete'):
            x, y = (left[i][0], left[j - 1][1])
            target = output[right[k][0]:right[l - 1][1]] if k < l else ''
            positions.update(entity.changed_positions(text[x:y], target, x))
            inserted += max(0, l - k - (j - i))
        elif tag == 'insert':
            inserted += l - k
    return Edits(frozenset(positions), inserted, method)

# pii_masker rewriter_eval.LEDGER_REWRITERS (0cecc09): rewriters whose ledger replays the saved output.
LEDGER_REWRITERS = frozenset({'openpipe_regen', 'gemma4_e4b_replace', 'qwen38_27b_replace', 'shinrai_pii'})


def reconstruct(record, system):
    text, output = (record.get('text'), record.get('scrubbed_text'))
    if not isinstance(text, str) or not isinstance(output, str):
        raise ValueError('missing_text_or_output')
    if text == output:
        return Edits(frozenset(), 0, 'unchanged_output')
    if system.startswith(('anonymizer_', 'regen')) or system in LEDGER_REWRITERS:
        replay_record = {k: v for k, v in record.items() if k != 'regen_copy_probabilities'}
        evidence = reconstruct_replacement(replay_record, system)
        if evidence.verified:
            positions, inserted = (set(), 0)
            for a, b, value in evidence.operations:
                local = align(text[a:b], value, record.get('language'))
                positions.update((a + p for p in local.positions))
                inserted += local.inserted_tokens
            return Edits(frozenset(positions), inserted, 'verified_replay')
        reason = evidence.reason
    else:
        reason = 'no_operation_evidence'
    estimate = align(text, output, record.get('language'))
    return Edits(estimate.positions, estimate.inserted_tokens, 'estimated_alignment', reason)
