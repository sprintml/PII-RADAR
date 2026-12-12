# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from typing import Final
from . import structural_checks as sc
from .shapes import SAME_TYPE, is_placeholder, looks_like, shape_verdict
from .validity import TEXT, TEXT_KINDS
PLACEHOLDER_TOKEN: Final = 'placeholder'
INVALID: Final = 'invalid'
VALID: Final = 'valid'

def categorize(surrogate: str, label: str, *, countries: sc.Countries=sc.NO_COUNTRIES, language: str | None=None) -> tuple[str, str]:
    """`(category, reason)` of one surrogate in a replaced span of the verifiable kind `label`.

    The reason names what the category rests on: the rule a failing value breaks, or the way a valid one passed
    (`structural_checks.RULE_NAMES`), or, for a wrong shape, the kind the surrogate is shaped like instead
    (`shapes.looks_like`, word shapes as `TEXT`).
    """
    if is_placeholder(surrogate):
        return (PLACEHOLDER_TOKEN, PLACEHOLDER_TOKEN)
    if all((shape_verdict(surrogate, kind) != SAME_TYPE for kind in sc.slot_kinds(label, countries))):
        kind = looks_like(surrogate)
        return (INVALID, TEXT if kind in TEXT_KINDS else kind)
    rule = sc.check(surrogate, label, countries=countries, language=language)
    return (VALID if rule in sc.ACCEPTED else INVALID, rule)
