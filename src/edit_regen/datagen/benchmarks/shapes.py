"""What `regen_conditioning.canonical` uses of pii_masker's `src/benchmarks/shapes.py` (commit 0cecc09), identical to
`iclr_eval.benchmarks.shapes`, which also holds the shape table.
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
