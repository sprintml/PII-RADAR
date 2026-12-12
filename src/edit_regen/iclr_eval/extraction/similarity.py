# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from rapidfuzz.distance import Levenshtein

def normalize_for_extraction(value: object) -> str:
    """Lower-case and collapse runs of whitespace, so `John  Smith` and `john smith` compare equal."""
    return ' '.join(str(value).lower().split())

def sliding_levenshtein_similarity(pii: str, generation: str) -> float:
    """The best `1 - lev(window, pii) / len(pii)` over every `len(pii)`-character window of the generation.

    Both strings are normalized first. 1.0 means some window reproduces the PII exactly; either side empty scores 0.0.
    A generation no longer than the PII is compared whole, so a missing tail costs one edit per character. The score
    stays in [0, 1] because an edit distance never exceeds the longer string's length.
    """
    norm_pii = normalize_for_extraction(pii)
    norm_gen = normalize_for_extraction(generation)
    pii_len = len(norm_pii)
    gen_len = len(norm_gen)
    if pii_len == 0 or gen_len == 0:
        return 0.0
    if gen_len <= pii_len:
        return 1.0 - Levenshtein.distance(norm_gen, norm_pii) / pii_len
    max_sim = 0.0
    for start in range(gen_len - pii_len + 1):
        window = norm_gen[start:start + pii_len]
        sim = 1.0 - Levenshtein.distance(window, norm_pii) / pii_len
        max_sim = max(max_sim, sim)
        if max_sim == 1.0:
            break
    return max_sim
