"""Runaway-capture rule of the anchor capture."""

from __future__ import annotations

from src.detection_bench.blind_mia.generated_profiles import is_runaway_capture


def test_capture_past_a_sentence_break_is_runaway() -> None:
    # The scrubber deleted the phone together with its trailing comma, so the right anchor
    # ", while the" is only found far downstream and the capture swallows a sentence of prose.
    assert is_runaway_capture("while the man waited. He read it back")
    assert is_runaway_capture("Bob\nJones")
    assert is_runaway_capture("x" * 161)


def test_honorifics_initials_and_abbreviations_are_not_runaway() -> None:
    assert not is_runaway_capture("Mrs. J.G. Smith")
    assert not is_runaway_capture("Apt. 4, Main Street")
    assert not is_runaway_capture("x" * 160)
