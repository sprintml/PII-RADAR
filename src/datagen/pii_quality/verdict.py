"""Graded verdicts for a single PII value: named `CheckResult`s folded worst-first into a `Verdict`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

from .taxonomy import Kind


class Status(StrEnum):
    """INVALID is reserved for definitive mechanical failures, being the only status that drives filtering; a
    heuristic miss is SUSPECT and a check that cannot run is UNCHECKED."""

    VALID = "valid"
    SUSPECT = "suspect"
    INVALID = "invalid"
    UNCHECKED = "unchecked"


# Ordered worst-first. UNCHECKED deliberately outranks VALID, so an advisory check that cannot run
# must be omitted rather than emitted as UNCHECKED.
STATUS_PRECEDENCE = (Status.INVALID, Status.SUSPECT, Status.UNCHECKED, Status.VALID)


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str = ""
    evidence: Mapping[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        record: dict[str, object] = {"name": self.name, "status": str(self.status)}
        if self.detail:
            record["detail"] = self.detail
        if self.evidence:
            record["evidence"] = dict(self.evidence)
        return record


def worst(statuses: Sequence[Status]) -> Status:
    """Fold check statuses into one, worst-first. An empty sequence is UNCHECKED."""
    present = set(statuses)
    return next((status for status in STATUS_PRECEDENCE if status in present), Status.UNCHECKED)


@dataclass(frozen=True)
class Verdict:
    kind: Kind
    status: Status
    checks: tuple[CheckResult, ...]

    @classmethod
    def from_checks(cls, kind: Kind, checks: Sequence[CheckResult]) -> Verdict:
        return cls(kind=kind, status=worst([c.status for c in checks]), checks=tuple(checks))

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.checks if c.status is Status.INVALID)

    @property
    def suspect_checks(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.checks if c.status is Status.SUSPECT)

    def as_dict(self) -> dict[str, object]:
        return {"kind": str(self.kind), "status": str(self.status), "checks": [c.as_dict() for c in self.checks]}


@dataclass(frozen=True)
class ValueContext:
    """Everything a validator may consult beyond the value itself, including the record's sibling values."""

    label: str
    kind: Kind
    reference_date: date
    language: str | None = None
    script: str | None = None
    region: str | None = None
    # One of `regions.SOURCE_*`; a stated region supports INVALID, an inferred one caps at SUSPECT.
    region_source: str | None = None
    sibling_values: Mapping[Kind, tuple[str, ...]] = field(default_factory=dict)

    def siblings(self, kind: Kind) -> tuple[str, ...]:
        return tuple(self.sibling_values.get(kind, ()))
