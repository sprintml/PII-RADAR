"""The honorifics `persons` drops from a name: the two sets of pii_masker's `src/benchmarks/gold_anchor.py` (commit
0cecc09), identical to `iclr_eval.benchmarks.gold_anchor`, which also holds the gold re-anchoring they come from.
"""

from __future__ import annotations

# Leading tokens cut off a PERSON_NAME (case-insensitive, an optional trailing dot). The dotted set is ambiguous
# without its dot (``Sr`` may be a suffix, ``Fr`` an initial) and is cut only when written ``Sr.``.
HONORIFICS = frozenset(
    {"mr", "mrs", "ms", "miss", "mx", "dr", "prof", "sir", "madam", "dame", "lord", "lady", "herr", "frau", "sra",
     "srta", "mme", "mlle", "mgr", "ing", "dott", "pan", "pani", "rev", "capt", "col", "sgt", "lt", "hon", "doc"}
)
DOTTED_HONORIFICS = frozenset({"sr", "hr", "fr", "med", "sig", "dipl", "univ", "habil"})
