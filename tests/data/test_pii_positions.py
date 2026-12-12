"""Character-span to token-position mapping (data/pii_positions.py)."""

from src.edit_regen.data.pii_positions import token_positions_for_spans, token_spans_for_spans


def test_token_spans_keep_each_annotated_pii_apart():
    """Two occurrences of one type are two PII, not one merged set of tokens."""
    offsets = [(0, 4), (4, 8), (9, 13), (13, 17), (18, 20)]
    annotations = {"EMAIL": [(0, 8), (9, 17)], "TIME": [(18, 20)]}
    grouped = token_spans_for_spans(offsets, annotations)
    assert grouped == {"EMAIL": [[0, 1], [2, 3]], "TIME": [[4]]}
    # The flattened view stays exactly the union of the grouped one, so the
    # masks and the spans cannot disagree about which tokens are annotated.
    flat = token_positions_for_spans(offsets, annotations)
    for key, spans in grouped.items():
        assert sorted({p for span in spans for p in span}) == flat[key]


def test_token_spans_merge_annotations_that_share_a_token():
    """One token cannot be two detections, so overlapping spans are one PII."""
    offsets = [(0, 4), (4, 8)]
    assert token_spans_for_spans(offsets, {"EMAIL": [(0, 6), (5, 8)]}) == {"EMAIL": [[0, 1]]}
