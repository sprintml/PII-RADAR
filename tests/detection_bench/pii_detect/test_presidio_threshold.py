"""Tests for PresidioDetector's score_threshold plumbing (no spaCy model needed).

The analyzer is stubbed so these run without ``en_core_web_lg``: what matters here is
that the cutoff reaches ``AnalyzerEngine.analyze`` and shows up in ``cache_key``, not
presidio's own filtering (which upstream already covers).
"""

from dataclasses import dataclass

import pytest

from src.detection_bench.pii_detect.presidio_detector import PresidioDetector


@dataclass(frozen=True)
class FakeResult:
    entity_type: str
    start: int
    end: int
    score: float


class FakeAnalyzer:
    """Stands in for AnalyzerEngine, recording the score_threshold it was handed.

    Applies the cutoff itself the way presidio does, so masking can be asserted too.
    """

    def __init__(self, results: tuple[FakeResult, ...]) -> None:
        self._results = results
        self.seen_thresholds: list[float | None] = []

    def analyze(
        self,
        text: str,
        entities: list[str],
        language: str,
        score_threshold: float | None = None,
    ) -> list[FakeResult]:
        self.seen_thresholds.append(score_threshold)
        cutoff = 0.0 if score_threshold is None else score_threshold
        return [r for r in self._results if r.score >= cutoff]


# "Ann called 555" -> PERSON at high confidence, PHONE_NUMBER at presidio's 0.4.
RESULTS = (
    FakeResult("PERSON", 0, 3, 0.85),
    FakeResult("PHONE_NUMBER", 11, 14, 0.40),
)
TEXT = "Ann called 555"


@pytest.mark.parametrize(
    ("threshold", "expected_types"),
    [
        (None, {"PERSON", "PHONE_NUMBER"}),
        (0.0, {"PERSON", "PHONE_NUMBER"}),
        (0.4, {"PERSON", "PHONE_NUMBER"}),
        (0.5, {"PERSON"}),
        (0.7, {"PERSON"}),
        (0.9, set()),
    ],
)
def test_threshold_is_forwarded_and_filters(threshold: float | None, expected_types: set[str]) -> None:
    analyzer = FakeAnalyzer(RESULTS)
    detector = PresidioDetector(analyzer=analyzer, score_threshold=threshold)

    detections = detector.detect(TEXT)

    assert analyzer.seen_thresholds == [threshold]
    assert {d.pii_type for d in detections} == expected_types


def test_threshold_of_half_drops_phone_from_masked_text() -> None:
    """Presidio's phone recognizer scores 0.4, so any cutoff >= 0.5 leaves phones in place."""
    detector = PresidioDetector(analyzer=FakeAnalyzer(RESULTS), score_threshold=0.5)

    assert detector.scrub(TEXT) == "[MASKED_PERSON] called 555"


def test_default_threshold_is_none_so_engine_default_applies() -> None:
    analyzer = FakeAnalyzer(RESULTS)
    detector = PresidioDetector(analyzer=analyzer)

    detector.detect(TEXT)

    assert analyzer.seen_thresholds == [None]


@pytest.mark.parametrize(
    ("threshold", "expected_key"),
    [
        (None, "presidio"),
        (0.5, "presidio:score_threshold=0.5"),
        (0.7, "presidio:score_threshold=0.7"),
    ],
)
def test_cache_key_distinguishes_thresholds(threshold: float | None, expected_key: str) -> None:
    detector = PresidioDetector(analyzer=FakeAnalyzer(RESULTS), score_threshold=threshold)

    assert detector.cache_key == expected_key


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_out_of_range_threshold_rejected(threshold: float) -> None:
    with pytest.raises(ValueError, match="score_threshold must be in"):
        PresidioDetector(analyzer=FakeAnalyzer(RESULTS), score_threshold=threshold)
