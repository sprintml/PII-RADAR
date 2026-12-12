"""Shape checks for regenerated values (trimmed: what `regen_conditioning.canonical` uses).

Trimmed copy for regen_train's `src/edit_regen/datagen`: only `DIGIT_RE` and `email_underneath` are kept, verbatim,
from pii_masker's `src/benchmarks/shapes.py` (commit 0cecc09). The shape table is scrubber-benchmark code and is not
ported.
"""

from __future__ import annotations

import re

from ..pii_quality.checks.contact import AT_TOKEN_RE, DOT_TOKEN_RE, SPACED_SEPARATOR_RE

DIGIT_RE = re.compile(r"\d")


def email_underneath(candidate: str) -> str:
    """The address under an `[at]` / `(dot)` obfuscation (`ada [at] x [dot] org`, `ada [at] x . org`), the spaces such
    a rendering puts around `@` and `.` removed. A string without the tokens comes back as it is, so `ada @ x . org`
    stays malformed: spacing is tolerated only as part of the obfuscation.
    """
    recovered = DOT_TOKEN_RE.sub(".", AT_TOKEN_RE.sub("@", candidate))
    if recovered == candidate:
        return candidate
    return SPACED_SEPARATOR_RE.sub(r"\1", recovered).strip()
