"""Rendering located slots into a template text: one splice, spans partitioned into masked and kept.

The span-annotated sources (OpenPII, Gretel, Privy) reach the slots through `render_spans`: their upstream spans,
whitespace-adjacent name parts fused into one FULL_NAME first.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field

from ..openpii_corpus.spans import splice
from .types import FULL_NAME, MERGED_NAME_LABEL, OPENPII_GIVEN_LABELS, OPENPII_SURNAME_LABEL, placeholder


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


@dataclass(frozen=True)
class RawSpan:
    """One upstream span on source-text offsets (an OpenPII `privacy_mask` entry, a Gretel or Privy span)."""

    start: int
    end: int
    label: str
    persona: int


def _gap_is_inline_space(text: str, start: int, end: int) -> bool:
    gap = text[start:end]
    return gap.isspace() and "\n" not in gap and "\r" not in gap


def _flush_run(run: list[RawSpan], given_labels: AbstractSet[str], surname_labels: AbstractSet[str]) -> list[RawSpan]:
    """A run fuses into one FULL_NAME only when it holds both a given-name part and a surname."""
    labels = {span.label for span in run}
    if len(run) > 1 and labels & given_labels and labels & surname_labels:
        return [RawSpan(start=run[0].start, end=run[-1].end, label=MERGED_NAME_LABEL, persona=run[0].persona)]
    return list(run)


def merge_name_parts(
    text: str,
    spans: Sequence[RawSpan],
    *,
    given_labels: AbstractSet[str] = OPENPII_GIVEN_LABELS,
    surname_labels: AbstractSet[str] = frozenset({OPENPII_SURNAME_LABEL}),
) -> list[RawSpan]:
    """Fuse whitespace-adjacent name parts of one persona; other labels pass through unchanged.

    The label sets default to OpenPII's; the Gretel and Privy adapters pass their own name-part labels.
    """
    part_labels = given_labels | surname_labels
    merged: list[RawSpan] = []
    run: list[RawSpan] = []
    for span in sorted(spans, key=lambda s: s.start):
        joins_run = (
            span.label in part_labels
            and bool(run)
            and run[-1].persona == span.persona
            and _gap_is_inline_space(text, run[-1].end, span.start)
        )
        if joins_run:
            run.append(span)
            continue
        merged.extend(_flush_run(run, given_labels, surname_labels))
        run = [span] if span.label in part_labels else []
        if not run:
            merged.append(span)
    merged.extend(_flush_run(run, given_labels, surname_labels))
    return merged


# What an upstream label renders as: `(template type, False)` for a placeholder, `(kept label, True)` verbatim.
SlotKind = Callable[[str], tuple[str, bool]]


def render_spans(
    text: str,
    spans: Sequence[RawSpan],
    kind_of: SlotKind,
    *,
    given_labels: AbstractSet[str] = OPENPII_GIVEN_LABELS,
    surname_labels: AbstractSet[str] = frozenset({OPENPII_SURNAME_LABEL}),
) -> Rendered:
    """Render upstream spans: name parts fused (`merge_name_parts`) into a FULL_NAME, every other span as `kind_of`
    says."""
    slots = []
    for span in merge_name_parts(text, spans, given_labels=given_labels, surname_labels=surname_labels):
        type_name, kept = (FULL_NAME, False) if span.label == MERGED_NAME_LABEL else kind_of(span.label)
        slots.append(Slot(start=span.start, end=span.end, type=type_name, source_label=span.label,
                          persona=span.persona, kept=kept))
    return render(text, slots)
