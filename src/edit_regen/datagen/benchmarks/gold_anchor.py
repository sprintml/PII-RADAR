"""Re-anchoring of gold spans (trimmed: the honorific sets `persons` uses).

Trimmed copy for regen_train's `src/edit_regen/datagen`: only `HONORIFICS` and `DOTTED_HONORIFICS` are kept, verbatim,
from pii_masker's `src/benchmarks/gold_anchor.py` (commit 0cecc09), for the trimmed `persons`. The re-anchoring itself
is scrubber-benchmark code and is not ported.
"""

from __future__ import annotations

# Leading tokens cut off a PERSON_NAME (case-insensitive, an optional trailing dot). The dotted set is ambiguous
# without its dot (``Sr`` may be a suffix, ``Fr`` an initial) and is cut only when written ``Sr.``.
HONORIFICS = frozenset(
    {"mr", "mrs", "ms", "miss", "mx", "dr", "prof", "sir", "madam", "dame", "lord", "lady", "herr", "frau", "sra",
     "srta", "mme", "mlle", "mgr", "ing", "dott", "pan", "pani", "rev", "capt", "col", "sgt", "lt", "hon", "doc"}
)
DOTTED_HONORIFICS = frozenset({"sr", "hr", "fr", "med", "sig", "dipl", "univ", "habil"})
