"""OpenPII rows -> template rows: offset-exact upstream spans, same-persona name parts fused first."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from ..openpii_corpus.synth_swap import _validated_mask
from .render import Slot, TemplateRow, render
from .types import (
    FULL_NAME,
    MERGED_NAME_LABEL,
    OPENPII_GIVEN_LABELS,
    OPENPII_SURNAME_LABEL,
    TEMPLATE_VERSION,
    TEMPLATE_VERSION_V1,
    TYPE_BY_OPENPII_LABEL,
    TYPE_BY_OPENPII_LABEL_V1,
)

SOURCE_OPENPII = "openpii"


@dataclass(frozen=True)
class RawSpan:
    """One upstream `privacy_mask` entry on source-text offsets."""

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


def _slot_for(span: RawSpan, type_by_label: Mapping[str, str]) -> Slot:
    if span.label == MERGED_NAME_LABEL:
        return Slot(start=span.start, end=span.end, type=FULL_NAME, source_label=span.label, persona=span.persona)
    type_name = type_by_label.get(span.label)
    if type_name is None:
        return Slot(start=span.start, end=span.end, type=span.label, source_label=span.label, persona=span.persona,
                    kept=True)
    return Slot(start=span.start, end=span.end, type=type_name, source_label=span.label, persona=span.persona)


def templatize_openpii(
    row: Mapping[str, object], row_idx: int, *, version: int = TEMPLATE_VERSION
) -> TemplateRow | str:
    """One upstream row to a template row, or a rejection code when its offsets are unusable.

    v1 keeps the labels behind the v2 types (USERNAME, URL, JOBTITLE, ...) verbatim in `kept_pii`.
    """
    type_by_label = TYPE_BY_OPENPII_LABEL_V1 if version == TEMPLATE_VERSION_V1 else TYPE_BY_OPENPII_LABEL
    text = str(row["source_text"])
    mask = _validated_mask(text, row.get("privacy_mask"))
    if isinstance(mask, str):
        return mask
    raw_spans = [
        RawSpan(start=int(entry["start"]), end=int(entry["end"]), label=str(entry["label"]),
                persona=int(entry.get("label_index") or 0))
        for entry in mask
    ]
    slots = [_slot_for(span, type_by_label) for span in merge_name_parts(text, raw_spans)]
    rendered = render(text, slots)
    return TemplateRow(
        source=SOURCE_OPENPII,
        source_id=str(row.get("uid", row_idx)),
        row_idx=row_idx,
        language=str(row.get("language", "")),
        script=str(row.get("script", "")),
        template=rendered.template,
        spans=rendered.spans,
        kept_pii=rendered.kept_pii,
    )
