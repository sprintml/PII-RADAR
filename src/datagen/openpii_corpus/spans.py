"""Offset-based splicing: replace located slots in a text and get back the exact spans of the new values.

Spans are produced at splice time, never re-derived by search, so `text[start:end]` always equals the value.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    """One annotated PII occurrence in a document text."""

    start: int
    end: int
    label: str
    value: str


def splice(
    text: str, slots: Sequence[tuple[int, int, str]], replacement_by_slot: Mapping[int, str]
) -> tuple[str, list[Span]]:
    """Replace non-overlapping `(start, end, label)` slots with new values by offset, returning text and spans.

    Emitted offsets refer to the output text, and the span list is parallel to `slots` in input order so callers can
    partition it by their own categories.
    """
    parts: list[str] = []
    spans: list[Span | None] = [None] * len(slots)
    cursor = length = 0
    for slot_idx in sorted(range(len(slots)), key=lambda i: slots[i][0]):
        start, end, label = slots[slot_idx]
        if start < cursor:
            raise ValueError(f"overlapping slots at offset {start}")
        value = replacement_by_slot[slot_idx]
        parts += [text[cursor:start], value]
        length += start - cursor
        spans[slot_idx] = Span(start=length, end=length + len(value), label=label, value=value)
        length += len(value)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), [span for span in spans if span is not None]
