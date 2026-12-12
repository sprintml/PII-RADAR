"""How a PII-RADAR span's frames are trained against its replacement and read back.

A span is a run of source tokens the gate edits. Its frames are what
``frame_expand`` makes of those tokens' states; a replacement objective pairs
the loss that trains them (:mod:`.losses`) with the reader that turns their
per-frame argmax back into tokens. The span bookkeeping ``generate`` does
around the decode -- planning every detected span's frames on the host and
splicing the replacements back into the copied tokens -- lives here too.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from torch import Tensor

from .losses import span_ctc_loss, span_left_to_right_ce_loss


def padded_span_bounds(
    positions: Tensor, source_start: int, source_end: int
) -> tuple[int, int]:
    """Map a span in unpadded source coordinates onto padded sequence positions.

    ``positions`` are the row's unmasked columns. The span's CTC frames come
    from expanding these token states, so no factor enters here.
    """
    if not 0 <= source_start < source_end <= positions.numel():
        raise ValueError("Source spans must be nonempty and in bounds")
    return int(positions[source_start]), int(positions[source_end - 1]) + 1


def contiguous_spans(mask: Sequence[bool]) -> list[tuple[int, int]]:
    """Return half-open ``(start, end)`` runs of true positions."""
    result, start = [], None
    for index, edit in enumerate([*mask, False]):
        if edit and start is None:
            start = index
        elif not edit and start is not None:
            result.append((start, index))
            start = None
    return result


def collapse_ctc(ids: Sequence[int], blank_token_id: int) -> list[int]:
    """Collapse repeated tokens, then drop blanks: the standard CTC decoder."""
    result, previous = [], None
    for value in ids:
        value = int(value)
        if value != previous and value != blank_token_id:
            result.append(value)
        previous = value
    return result


def read_left_to_right(ids: Sequence[int], stop_token_id: int) -> list[int]:
    """Every token before the first stop: the left-to-right decoder.

    Repeats are kept, since nothing in this reading marks one off as an
    alignment artifact; the frames after the stop were never supervised.
    """
    result = []
    for value in ids:
        value = int(value)
        if value == stop_token_id:
            break
        result.append(value)
    return result


@dataclass(frozen=True)
class ReplacementObjective:
    """How a span's frames are trained against its replacement and read back.

    ``checkpoint_name`` is what a checkpoint records as its ``objective``, an
    identity key, so a model never restores weights trained under the other
    reading. ``loss`` takes ``(hidden, spans, expand, unembedding, pad,
    frames_per_token)`` and returns the batch's summed negative
    log-likelihood; ``log_name`` is the training-log key its per-token mean
    is reported under.
    """

    checkpoint_name: str
    loss: Callable[..., Tensor]
    read: Callable[[Sequence[int], int], list[int]]
    log_name: str


REPLACEMENT_OBJECTIVES: dict[str, ReplacementObjective] = {
    # PAD-blank CTC over all of a span's frames, read back by collapsing.
    "ctc": ReplacementObjective(
        "single-pass-expanded-ctc-v1", span_ctc_loss, collapse_ctc, "ctc_loss"
    ),
    # The replacement from the span's first frame on, PAD as its stop.
    "left_to_right_ce": ReplacementObjective(
        "single-pass-expanded-left-to-right-ce-v1",
        span_left_to_right_ce_loss,
        read_left_to_right,
        "ce_loss",
    ),
}


def plan_detected_spans(
    scored: Tensor, input_ids: Tensor, edit_mask: Tensor, upsample_factor: int
) -> tuple[list[list[int]], list[list[tuple[int, int, int, int]]], list[int], list[int]]:
    """Plan the decode of every detected span on the host.

    Returns each row's scored source tokens; each row's spans as ``(start,
    end, first frame, frame count)``, in source coordinates and in the order
    their frames are decoded; and the ``(row, column)`` of every token state
    those frames expand from.
    """
    mask, ids, edits = scored.cpu(), input_ids.cpu(), edit_mask.cpu()
    rows: list[int] = []
    columns: list[int] = []
    sources: list[list[int]] = []
    plans: list[list[tuple[int, int, int, int]]] = []
    for row in range(input_ids.shape[0]):
        keep = mask[row]
        positions = keep.nonzero(as_tuple=True)[0]
        sources.append(ids[row][keep].tolist())
        plan = []
        for start, end in contiguous_spans(edits[row][keep].tolist()):
            low, high = padded_span_bounds(positions, start, end)
            frames = (high - low) * upsample_factor
            plan.append((start, end, len(columns) * upsample_factor, frames))
            rows.extend([row] * (high - low))
            columns.extend(range(low, high))
        plans.append(plan)
    return sources, plans, rows, columns


def splice_replacements(
    sources: Sequence[list[int]],
    plans: Sequence[Sequence[tuple[int, int, int, int]]],
    predicted: Sequence[int],
    read: Callable[[Sequence[int]], list[int]],
) -> list[list[int]]:
    """Copy each row's source tokens, with every planned span replaced by its frames' reading."""
    sequences = []
    for source, plan in zip(sources, plans, strict=True):
        result, cursor = [], 0
        for start, end, offset, count in plan:
            result.extend(source[cursor:start])
            result.extend(read(predicted[offset : offset + count]))
            cursor = end
        result.extend(source[cursor:])
        sequences.append(result)
    return sequences
