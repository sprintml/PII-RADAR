"""Rendering located slots into a template text: one splice, spans partitioned into masked and kept."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ..openpii_corpus.spans import splice
from .types import placeholder


@dataclass(frozen=True)
class Slot:
    """One located PII occurrence in the source text.

    For a masked slot `type` is the template type and `source_label` the upstream label or key; for a
    kept slot `type` is the exported `kept_pii` label and the text is left verbatim.
    """

    start: int
    end: int
    type: str
    source_label: str
    persona: int
    kept: bool = False


@dataclass(frozen=True)
class TemplateRow:
    """One exported document; `spans` and `kept_pii` carry output-text offsets."""

    source: str
    source_id: str
    row_idx: int
    language: str
    script: str
    template: str
    spans: tuple[dict[str, object], ...] = ()
    kept_pii: tuple[dict[str, object], ...] = ()
    unlocated: tuple[dict[str, str], ...] = ()
    possible_leak: bool = False
    extra: dict[str, object] = field(default_factory=dict, compare=False)

    @property
    def n_masked(self) -> int:
        return len(self.spans)

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "source_id": self.source_id,
            "row_idx": self.row_idx,
            "language": self.language,
            "script": self.script,
            "template": self.template,
            "spans": list(self.spans),
            "kept_pii": list(self.kept_pii),
            "unlocated": list(self.unlocated),
            "possible_leak": self.possible_leak,
            "n_masked": self.n_masked,
        }


@dataclass(frozen=True)
class Rendered:
    template: str
    spans: tuple[dict[str, object], ...]
    kept_pii: tuple[dict[str, object], ...]


def render(text: str, slots: Sequence[Slot]) -> Rendered:
    """Replace masked slots with placeholders and leave kept ones verbatim, in a single splice.

    Kept slots take part in the splice so their output offsets are exact and they can never nest inside
    a masked slot (the splice raises on overlap).
    """
    ordered = sorted(slots, key=lambda slot: (slot.start, slot.end))
    splice_slots = [(slot.start, slot.end, slot.type) for slot in ordered]
    replacement_by_slot = {
        index: text[slot.start:slot.end] if slot.kept else placeholder(slot.type) for index, slot in enumerate(ordered)
    }
    template, spans = splice(text, splice_slots, replacement_by_slot)
    masked: list[dict[str, object]] = []
    kept: list[dict[str, object]] = []
    for slot, span in zip(ordered, spans):
        if slot.kept:
            kept.append(
                {"start": span.start, "end": span.end, "label": slot.type, "value": span.value, "persona": slot.persona}
            )
        else:
            masked.append(
                {
                    "start": span.start,
                    "end": span.end,
                    "type": slot.type,
                    "source_label": slot.source_label,
                    "value": text[slot.start:slot.end],
                    "persona": slot.persona,
                }
            )
    return Rendered(template=template, spans=tuple(masked), kept_pii=tuple(kept))
