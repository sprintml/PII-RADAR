"""Character-span primitives: placeholder filling, name merging, and offset-based splicing.

Spans are produced at fill time, never re-derived by search, so `text[start:end]` always equals the value.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .constants import NAME_LABEL_SET, UNIFIED_NAME_LABEL

PLACEHOLDER_RE = re.compile(r"\[([A-Z0-9]+)_1\]")
# Anything bracket-shaped that survives filling: spaced variants, typo'd labels, other indices.
SUSPECT_PLACEHOLDER_RE = re.compile(r"\[[^\[\]]*(?:PLACEHOLDER|_\s*\d+)[^\[\]]*\]")
# Relaxed variant for offset-spliced texts, where bracketed handles like "[priya_78]" are legitimate.
PLACEHOLDER_WORD_RE = re.compile(r"\[[^\[\]]*PLACEHOLDER[^\[\]]*\]")


@dataclass(frozen=True)
class Span:
    """One annotated PII occurrence in a document text."""

    start: int
    end: int
    label: str
    value: str

    def as_dict(self) -> dict[str, object]:
        return {"start": self.start, "end": self.end, "label": self.label, "value": self.value}


def fill_with_spans(masked_text: str, value_by_label: Mapping[str, str]) -> tuple[str, list[Span]]:
    """Substitute every `[LABEL_1]` placeholder left to right, recording the resulting spans."""
    parts: list[str] = []
    spans: list[Span] = []
    cursor = 0
    length = 0
    for match in PLACEHOLDER_RE.finditer(masked_text):
        label = match.group(1)
        value = value_by_label[label]
        parts.append(masked_text[cursor:match.start()])
        length += match.start() - cursor
        spans.append(Span(start=length, end=length + len(value), label=label, value=value))
        parts.append(value)
        length += len(value)
        cursor = match.end()
    parts.append(masked_text[cursor:])
    return "".join(parts), spans


def merge_name_spans(text: str, spans: Sequence[Span]) -> list[Span]:
    """Merge whitespace-adjacent name-part spans into unified NAME spans; a lone part is relabeled NAME too."""
    name_like = NAME_LABEL_SET | {UNIFIED_NAME_LABEL}
    merged: list[Span] = []
    for span in sorted(spans, key=lambda s: s.start):
        if (
            span.label in name_like
            and merged
            and merged[-1].label == UNIFIED_NAME_LABEL
            and text[merged[-1].end:span.start].isspace()
        ):
            previous = merged.pop()
            merged.append(
                Span(start=previous.start, end=span.end, label=UNIFIED_NAME_LABEL, value=text[previous.start:span.end])
            )
            continue
        label = UNIFIED_NAME_LABEL if span.label in name_like else span.label
        merged.append(Span(start=span.start, end=span.end, label=label, value=span.value))
    return merged


def splice(
    text: str,
    slots: Sequence[tuple[int, int, str]],
    replacement_by_slot: Mapping[int, str],
) -> tuple[str, list[Span]]:
    """Replace `(start, end, label)` slots with new values by offset, returning text and spans.

    Slots must be non-overlapping. Emitted offsets refer to the output text, and the returned span
    list is parallel to `slots` in input order so callers can partition it by their own categories.
    """
    ordered = sorted(range(len(slots)), key=lambda i: slots[i][0])
    parts: list[str] = []
    spans: list[Span | None] = [None] * len(slots)
    cursor = 0
    length = 0
    for slot_idx in ordered:
        start, end, label = slots[slot_idx]
        if start < cursor:
            raise ValueError(f"overlapping slots at offset {start}")
        value = replacement_by_slot[slot_idx]
        parts.append(text[cursor:start])
        length += start - cursor
        spans[slot_idx] = Span(start=length, end=length + len(value), label=label, value=value)
        parts.append(value)
        length += len(value)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), [span for span in spans if span is not None]
