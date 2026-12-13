"""Render a rewriter's edits as `[MASKED]` regions of its source text.

Anonymizer masks use complete replayed operation spans. Other rewrites, and
Anonymizer outputs without replayable ledgers, use gold-blind alignment expanded
to word pieces. Inserted output text has no source position and is dropped.
Saved twins retain the evidence route and reason alongside validated source spans.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from .entity_replacement import substantive
from .rewriter_eval import Edits, reconstruct
from .selection_tokens import source_tokens

MASK = "[MASKED]"
# Suffix of a rewriter's masked twin: `privasis_cleaner` -> `privasis_cleaner_masked`. The twin is not in
# `common.scrubber_names.REWRITE_SCRUBBERS`, so the evaluations read it as a masker.
MASKED_SUFFIX = "_masked"
# Side column with one `[start, end)` source interval per mask, in text order.
MASKED_SPANS_COLUMN = "masked_spans"

Span = tuple[int, int]


def masked_scrubber_name(scrubber: str) -> str:
    """The tag of `scrubber`'s masked twin."""
    return f"{scrubber}{MASKED_SUFFIX}"


def word_pieces(text: str, language: object = None) -> list[Span]:
    """Maximal runs of substantive characters that do not cross a source-token boundary, in text order."""
    boundaries = {edge for token in source_tokens(text, language) for edge in token}
    pieces: list[Span] = []
    start: int | None = None
    for index, char in enumerate(text):
        if start is not None and (index in boundaries or not substantive(char)):
            pieces.append((start, index))
            start = None
        if start is None and substantive(char):
            start = index
    if start is not None:
        pieces.append((start, len(text)))
    return pieces


def mask_regions(text: str, changed: Collection[int], language: object = None) -> tuple[Span, ...]:
    """The word pieces holding a changed position, merged across gaps without substantive characters or line breaks."""
    regions: list[Span] = []
    for start, end in word_pieces(text, language):
        if not any(index in changed for index in range(start, end)):
            continue
        if regions:
            gap = text[regions[-1][1] : start]
            if "\n" not in gap and not any(substantive(char) for char in gap):
                regions[-1] = (regions[-1][0], end)
                continue
        regions.append((start, end))
    return tuple(regions)


def apply_masks(text: str, regions: Sequence[Span]) -> str:
    """`text` with each of the sorted, disjoint `regions` replaced by `MASK`."""
    parts: list[str] = []
    cursor = 0
    for start, end in regions:
        if not cursor <= start < end <= len(text):
            raise ValueError(f"Mask region {(start, end)} is unsorted, overlapping or outside a text of {len(text)}")
        parts.extend((text[cursor:start], MASK))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def mask_record(record: Mapping[str, object], scrubber: str) -> tuple[dict[str, object], Edits]:
    """The record with `scrubbed_text` rebuilt as its source text masked wherever `scrubber` edited it.

    The edits are returned alongside for statistics (evidence route, inserted tokens).
    """
    from ..common.scrubber_names import is_anonymizer
    from .selection import reconstruct as selection_reconstruct

    if is_anonymizer(scrubber):
        selection = selection_reconstruct(record, scrubber)
        if selection.verified:
            regions = selection.intervals
            edits = Edits(frozenset(i for a, b in regions for i in range(a, b)),
                          0, "verified_replay")
        else:
            edits = reconstruct(record, scrubber)
            regions = mask_regions(str(record["text"]), edits.positions, record.get("language"))
    else:
        edits = reconstruct(record, scrubber)
        regions = mask_regions(str(record["text"]), edits.positions, record.get("language"))
    text = str(record["text"])
    masked = {**record, "scrubbed_text": apply_masks(text, regions),
              MASKED_SPANS_COLUMN: [[start, end] for start, end in regions],
              "mask_evidence": edits.evidence, "mask_reason": edits.reason,
              "mask_inserted_tokens": edits.inserted_tokens}
    return masked, edits
