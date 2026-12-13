"""Search primitives."""

from src.detection_bench.common.text import digit_pattern, match_view


def test_digit_pattern():
    assert digit_pattern("ab12") is None
    pattern = digit_pattern("+48 600-123-456")
    assert pattern is not None
    assert pattern.search("call 48600123456 now")
    assert pattern.search("call 48 600 123 456 now")
    assert not pattern.search("call 148600123456 now")


def test_match_view_keeps_offsets():
    text = "Dr. Chiu S.\xa0Lin‑X"
    view = match_view(text)
    assert len(view) == len(text)
    assert view == "Dr. Chiu S. Lin-X"
