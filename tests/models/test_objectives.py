"""The span bookkeeping around the ReGen decode: planning detected spans and splicing them back."""

import torch

from src.edit_regen.models.objectives import (
    collapse_ctc,
    plan_detected_spans,
    splice_replacements,
)


def test_detected_spans_are_planned_in_source_coordinates_and_spliced_back():
    # Row 0 is left padded and edits its last two tokens; row 1 edits its
    # first and its last token, two spans of one token each.
    input_ids = torch.tensor([[0, 5, 6, 7], [8, 9, 10, 11]])
    scored = torch.tensor([[False, True, True, True], [True, True, True, True]])
    edit_mask = torch.tensor([[False, False, True, True], [True, False, False, True]])

    sources, plans, rows, columns = plan_detected_spans(
        scored, input_ids, edit_mask, upsample_factor=2
    )

    assert sources == [[5, 6, 7], [8, 9, 10, 11]]
    # (source start, source end, first frame, frame count)
    assert plans == [[(1, 3, 0, 4)], [(0, 1, 4, 2), (3, 4, 6, 2)]]
    assert (rows, columns) == ([0, 0, 1, 1], [2, 3, 0, 3])

    predicted = [20, 20, 0, 21, 22, 0, 0, 0]
    spliced = splice_replacements(sources, plans, predicted, lambda ids: collapse_ctc(ids, 0))
    # The last span's frames are all blank, so it is deleted.
    assert spliced == [[5, 20, 21], [22, 9, 10]]
