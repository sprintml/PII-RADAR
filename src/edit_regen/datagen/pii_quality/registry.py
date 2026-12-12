"""Validator registry: one checker per `Kind`, populated at import time via `@register`."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .taxonomy import CHECKABLE_KINDS, Kind
from .verdict import CheckResult, Status, ValueContext, Verdict

Validator = Callable[[str, ValueContext], Sequence[CheckResult]]

VALIDATOR_BY_KIND: dict[Kind, Validator] = {}


def register(*kinds: Kind) -> Callable[[Validator], Validator]:
    """Bind a validator function to one or more kinds."""

    def decorate(validator: Validator) -> Validator:
        for kind in kinds:
            if kind in VALIDATOR_BY_KIND:
                raise ValueError(f"validator for {kind} already registered")
            VALIDATOR_BY_KIND[kind] = validator
        return validator

    return decorate


def _ensure_checks_loaded() -> None:
    """Import the check modules for their registration side effects."""
    from . import checks as _checks  # noqa: F401


def list_validated_kinds() -> tuple[Kind, ...]:
    _ensure_checks_loaded()
    return tuple(sorted(VALIDATOR_BY_KIND, key=str))


def validate_value(value: str, context: ValueContext) -> Verdict:
    """Run the validator registered for `context.kind` and fold its checks into one verdict."""
    _ensure_checks_loaded()
    from .coherence import SUPERSEDED_BY_CORROBORATION, corroborations

    validator = VALIDATOR_BY_KIND.get(context.kind)
    if validator is None:
        reason = "kind_unchecked" if context.kind not in CHECKABLE_KINDS else "no_value_validator"
        return Verdict.from_checks(context.kind, [CheckResult(reason, Status.UNCHECKED)])
    if not value or not value.strip():
        return Verdict.from_checks(context.kind, [CheckResult("empty_value", Status.INVALID)])
    checks = list(validator(value, context))
    corroborated = corroborations(value, context)
    if corroborated:
        # The deferring placeholder must go, since UNCHECKED would outrank the new VALID.
        checks = [c for c in checks if c.name not in SUPERSEDED_BY_CORROBORATION]
        checks.extend(corroborated)
    return Verdict.from_checks(context.kind, checks)
