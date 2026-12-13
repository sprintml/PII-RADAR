import pytest

from src.detection_bench.pii_detect.base import PIIDetection, SpanDetector
from src.detection_bench.pii_detect.masking_utils import mask_text_with_detections


def _detection(start: int, end: int) -> PIIDetection:
    return PIIDetection("EMAIL", "value", start, end, 1.0, "test")


@pytest.mark.parametrize("start,end", [(-1, 2), (2, 2), (3, 2), (0, 4)])
def test_masking_rejects_invalid_detection_offsets(start, end):
    with pytest.raises(ValueError, match="Invalid detection span"):
        mask_text_with_detections("abc", [_detection(start, end)])


class _ShortDetector(SpanDetector):
    name = "short"
    supported_entities = ("EMAIL",)

    def detect_batch(self, texts):
        return [[]] if texts else []


def test_span_detector_rejects_wrong_batch_cardinality():
    with pytest.raises(ValueError, match="1 result groups for 2 texts"):
        _ShortDetector().scrub_batch(["one", "two"])
