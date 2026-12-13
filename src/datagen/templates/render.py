"""Rendering located slots into a template: one splice, spans partitioned into masked and kept.

The span-annotated sources (OpenPII, Gretel, Privy) reach the slots through `render_spans`: their upstream spans,
whitespace-adjacent name parts fused into one FULL_NAME first.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, fields
from typing import Any

from ..openpii_corpus.spans import splice
from .types import FULL_NAME, MERGED_NAME_LABEL, placeholder


@dataclass(frozen=True)
class Slot:
    """One located PII occurrence in the source text. For a masked slot `type` is the template type and
    `source_label` the upstream label or key; for a kept slot `type` is its `kept_pii` label and the text stays."""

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

    def as_dict(self) -> dict[str, object]:
        row = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "extra"}
        lists = {name: list(row[name]) for name in ("spans", "kept_pii", "unlocated")}
        return {**row, **lists, "n_masked": len(self.spans)}


def render(text: str, slots: Sequence[Slot]) -> dict[str, Any]:
    """The `template`, `spans` and `kept_pii` of a text: masked slots replaced by placeholders, kept ones verbatim.

    Kept slots take part in the splice so their output offsets are exact and they can never nest inside a masked
    slot (the splice raises on overlap).
    """
    ordered = sorted(slots, key=lambda slot: (slot.start, slot.end))
    replacements = {index: text[slot.start:slot.end] if slot.kept else placeholder(slot.type)
                    for index, slot in enumerate(ordered)}
    template, spans = splice(text, [(slot.start, slot.end, slot.type) for slot in ordered], replacements)
    masked: list[dict[str, object]] = []
    kept: list[dict[str, object]] = []
    for slot, span in zip(ordered, spans):
        if slot.kept:
            kept.append({"start": span.start, "end": span.end, "label": slot.type, "value": span.value,
                         "persona": slot.persona})
        else:
            masked.append({"start": span.start, "end": span.end, "type": slot.type, "source_label": slot.source_label,
                           "value": text[slot.start:slot.end], "persona": slot.persona})
    return {"template": template, "spans": tuple(masked), "kept_pii": tuple(kept)}


@dataclass(frozen=True)
class RawSpan:
    """One upstream span on source-text offsets (an OpenPII `privacy_mask` entry, a Gretel or Privy span)."""

    start: int
    end: int
    label: str
    persona: int


def _fused_names(text: str, spans: Sequence[RawSpan], given: AbstractSet[str],
                 surnames: AbstractSet[str]) -> list[RawSpan]:
    """The spans in text order, each run of whitespace-adjacent name parts of one persona fused into one
    `MERGED_NAME_LABEL` span when it holds both a given-name part and a surname."""
    merged: list[RawSpan] = []
    run: list[RawSpan] = []

    def flush() -> None:
        labels = {span.label for span in run}
        if len(run) > 1 and labels & given and labels & surnames:
            merged.append(RawSpan(run[0].start, run[-1].end, MERGED_NAME_LABEL, run[0].persona))
        else:
            merged.extend(run)

    for span in sorted(spans, key=lambda s: s.start):
        is_part = span.label in given or span.label in surnames
        gap = text[run[-1].end:span.start] if run else ""
        if is_part and run and run[-1].persona == span.persona and gap.isspace() and not {"\n", "\r"} & set(gap):
            run.append(span)
            continue
        flush()
        run = [span] if is_part else []
        if not is_part:
            merged.append(span)
    flush()
    return merged


def render_spans(text: str, spans: Sequence[RawSpan], kind_of: Callable[[str], tuple[str, bool]], *,
                 given_labels: AbstractSet[str], surname_labels: AbstractSet[str]) -> dict[str, Any]:
    """Render upstream spans: fused name parts as a FULL_NAME, every other span as `kind_of` says, `(template type,
    False)` for a placeholder or `(kept label, True)` verbatim."""
    slots = []
    for span in _fused_names(text, spans, given_labels, surname_labels):
        type_name, kept = (FULL_NAME, False) if span.label == MERGED_NAME_LABEL else kind_of(span.label)
        slots.append(Slot(span.start, span.end, type_name, span.label, span.persona, kept))
    return render(text, slots)
