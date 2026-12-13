"""The context a single PII value is judged in."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

from .taxonomy import Kind


@dataclass(frozen=True)
class ValueContext:
    """Everything a validator may consult beyond the value itself, including the record's sibling values."""

    dataset: str
    label: str
    kind: Kind
    reference_date: date
    language: str | None = None
    script: str | None = None
    region: str | None = None
    # How the region was arrived at; a stated region supports INVALID, an inferred one caps at SUSPECT.
    region_source: str | None = None
    locale: str | None = None
    document_text: str | None = None
    span: tuple[int, int] | None = None
    sibling_values: Mapping[Kind, tuple[str, ...]] = field(default_factory=dict)

    def siblings(self, kind: Kind) -> tuple[str, ...]:
        return tuple(self.sibling_values.get(kind, ()))
