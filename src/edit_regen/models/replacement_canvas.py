"""Source-coordinate canvas construction and decoding for span replacement.

The gate sees the original document. A second bidirectional pass keeps each
source span and appends a fixed number of existing PAD tokens as output slots.
Only those slots receive replacement loss. Slot count never depends on target
length: :func:`make_canvas` takes only source coordinates, and target IDs enter
after the forward pass, for supervision only. No parameters, embedding rows,
projectors or heads are added — PAD is both the CE stop token and the CTC blank.
"""

from __future__ import annotations

import torch


def collapse_ctc(ids, blank_token_id):
    """Collapse repeated tokens, then drop blanks: the standard CTC decoder."""
    result, previous = [], None
    for value in ids:
        value = int(value)
        if value != previous and value != blank_token_id:
            result.append(value)
        previous = value
    return result


def decode_span(ids, blank_token_id, replacement_objective="ctc"):
    """Decode one span's slots under the objective that supervised them."""
    if replacement_objective == "ctc":
        return collapse_ctc(ids, blank_token_id)
    if replacement_objective != "ce":
        raise ValueError(f"Unknown replacement objective: {replacement_objective}")
    output = []
    for token in ids:
        if int(token) == int(blank_token_id):
            break
        output.append(int(token))
    return output


def make_canvas(source_ids, spans, *, canvas_slots, slot_token_id):
    """Return expanded IDs and output-slot intervals; never inspect targets."""
    if canvas_slots <= 0:
        raise ValueError("canvas_slots must be positive")
    result, intervals, cursor = [], [], 0
    for span in spans:
        start, end = int(span["source_start"]), int(span["source_end"])
        if not cursor <= start < end <= len(source_ids):
            raise ValueError("Source spans must be sorted, nonoverlapping and in bounds")
        result.extend(source_ids[cursor:end])
        intervals.append((len(result), len(result) + canvas_slots))
        result.extend([int(slot_token_id)] * canvas_slots)
        cursor = end
    result.extend(source_ids[cursor:])
    return result, intervals


def pad_rows(rows, pad_token_id, device):
    """Right-pad canvas rows; slot positions stay visible, padding does not."""
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), int(pad_token_id), dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
        mask[i, :len(row)] = 1
    return ids, mask


def contiguous_spans(mask):
    """Return source-coordinate spans covering each run of true positions."""
    result, start = [], None
    for i, edit in enumerate([*mask, False]):
        if edit and start is None:
            start = i
        elif not edit and start is not None:
            result.append({"source_start": start, "source_end": i})
            start = None
    return result


@torch.no_grad()
def regenerate(model, input_ids, attention_mask, encoder_input_ids, encoder_attention_mask,
               copy_threshold=0.5, canvas_slots=None, blank_token_id=None,
               replacement_objective=None):
    """Detect, decode variable-length spans, and preserve all copied source IDs."""
    if canvas_slots is None:
        canvas_slots = model.replacement_canvas_slots
    if blank_token_id is None:
        blank_token_id = model.replacement_slot_token_id
    if replacement_objective is None:
        replacement_objective = model.replacement_objective
    if replacement_objective is None:
        raise ValueError(
            "regenerate requires a replacement objective; the model is configured "
            "for the aligned-CE path"
        )
    profile = model.encoder(encoder_input_ids, encoder_attention_mask)
    hidden = model.forward_backbone(input_ids=input_ids, attention_mask=attention_mask, profile_code=profile)
    edit_mask = model.copy_gate(hidden).squeeze(-1).sigmoid().lt(copy_threshold) & attention_mask.bool()
    sources, span_rows, canvas_rows, interval_rows = [], [], [], []
    for row in range(len(input_ids)):
        source = input_ids[row][attention_mask[row].bool()].tolist()
        spans = contiguous_spans(edit_mask[row][attention_mask[row].bool()].tolist())
        canvas, intervals = make_canvas(source, spans, canvas_slots=canvas_slots, slot_token_id=blank_token_id)
        sources.append(source)
        span_rows.append(spans)
        canvas_rows.append(canvas)
        interval_rows.append(intervals)
    ids, mask = pad_rows(canvas_rows, blank_token_id, input_ids.device)
    hidden = model.forward_backbone(input_ids=ids, attention_mask=mask, profile_code=profile)
    outputs = []
    for row, source in enumerate(sources):
        result, cursor = [], 0
        for span, (start, end) in zip(span_rows[row], interval_rows[row], strict=True):
            predicted = model.get_output_embeddings()(hidden[row, start:end]).argmax(-1).tolist()
            result.extend(source[cursor:span["source_start"]])
            result.extend(decode_span(predicted, blank_token_id, replacement_objective))
            cursor = span["source_end"]
        result.extend(source[cursor:])
        outputs.append(result)
    return outputs, edit_mask


__all__ = [
    "collapse_ctc",
    "contiguous_spans",
    "decode_span",
    "make_canvas",
    "pad_rows",
    "regenerate",
]
