"""Tests for the pplx-pii-masking wrapper: label mapping, windowing and batching (no GPU or network needed)."""

from dataclasses import dataclass

import pytest
import torch

from src.detection_bench.pii_detect.pplx_detector import (
    DEFAULT_PPLX_LABEL_MAPPING,
    PPLX_WINDOW_TOKENS,
    PplxDetector,
)

# Characters per fake token, so a window covers `chars_per_token * max_length` characters of the document.
CHARS_PER_TOKEN = 4
NUM_LABELS = 37


@dataclass(frozen=True)
class FakeSpan:
    """Stands in for the checkpoint's `PredictedSpan`."""

    start: int
    end: int
    label: str
    score: float = 0.9


class FakeTokenizer:
    """Cuts each text into fixed-width tokens and windows them exactly as a fast tokenizer would."""

    is_fast = True
    pad_token_id = 0

    def __call__(self, texts, return_offsets_mapping, truncation, max_length, return_overflowing_tokens, stride):
        input_ids, offset_mapping, owners = [], [], []
        for owner, text in enumerate(texts):
            offsets = [
                (start, min(start + CHARS_PER_TOKEN, len(text)))
                for start in range(0, len(text), CHARS_PER_TOKEN)
            ]
            step = max_length - stride
            for first in range(0, max(len(offsets), 1), step):
                window = offsets[first : first + max_length]
                if not window:
                    break
                input_ids.append(list(range(len(window))))
                offset_mapping.append(window)
                owners.append(owner)
                if first + max_length >= len(offsets):
                    break
        return {
            "input_ids": input_ids,
            "offset_mapping": offset_mapping,
            "overflow_to_sample_mapping": owners,
        }


class FakeViterbi:
    """Returns the canned spans of the owning text that fall inside the window's character coverage."""

    def __init__(self, spans_by_text: dict[str, tuple[FakeSpan, ...]]) -> None:
        self._spans_by_text = spans_by_text

    def decode(self, logits, offset_mapping, text=None):
        first, last = offset_mapping[0][0], offset_mapping[-1][1]
        return [span for span in self._spans_by_text.get(text, ()) if first <= span.start and span.end <= last]


class FakeModel:
    """Records the shape of every forward and answers with zero logits."""

    def __init__(self, spans_by_text: dict[str, tuple[FakeSpan, ...]]) -> None:
        self.viterbi = FakeViterbi(spans_by_text)
        self.forward_shapes: list[tuple[int, int]] = []

    def __call__(self, input_ids, attention_mask):
        self.forward_shapes.append(tuple(input_ids.shape))

        class Output:
            logits = torch.zeros((*input_ids.shape, NUM_LABELS))

        return Output()


@pytest.fixture
def make_detector(monkeypatch):
    def _make(
        spans_by_text: dict[str, tuple[FakeSpan, ...]],
        *,
        batch_size: int = 8,
        window_tokens: int = PPLX_WINDOW_TOKENS,
        stride_tokens: int = 2,
        max_batch_tokens: int = 10_000,
    ) -> tuple[PplxDetector, FakeModel]:
        def _fake_init(self) -> None:
            self._device = "cpu"
            self._model_name = "fake/pplx"
            self._batch_size = batch_size
            self._window_tokens = window_tokens
            self._stride_tokens = stride_tokens
            self._max_batch_tokens = max_batch_tokens
            self._torch = torch
            self._tokenizer = FakeTokenizer()
            self._pad_id = 0
            self._model = FakeModel(spans_by_text)
            self._init_labels(None)

        monkeypatch.setattr(PplxDetector, "__init__", _fake_init)
        detector = PplxDetector()
        return detector, detector._model

    return _make


def test_every_model_type_maps_to_a_canonical_label(make_detector):
    text = "x" * 40
    spans = tuple(
        FakeSpan(index * 4, index * 4 + 4, raw.lower()) for index, raw in enumerate(DEFAULT_PPLX_LABEL_MAPPING)
    )
    detector, _ = make_detector({text: spans})
    [detections] = detector.detect_batch([text])
    assert [d.pii_type for d in detections] == list(DEFAULT_PPLX_LABEL_MAPPING.values())
    assert all(d.detector_name == "pplx" for d in detections)


def test_other_pii_masks_as_the_untyped_label(make_detector):
    text = "call me maybe"
    detector, _ = make_detector({text: (FakeSpan(0, 4, "other_pii"),)})
    assert detector.scrub(text) == "[MASKED_UNKNOWN] me maybe"


def test_long_documents_are_windowed_rather_than_truncated(make_detector):
    # Four tokens per window over a text of ten tokens: the tail is only reachable from a later window.
    text = "".join(f"{index:04d}" for index in range(10))
    tail = FakeSpan(32, 36, "private_phone")
    detector, model = make_detector({text: (FakeSpan(0, 4, "private_person"), tail)}, window_tokens=4)
    [detections] = detector.detect_batch([text])
    assert len(model.forward_shapes) >= 1
    assert [(d.pii_type, d.start, d.end) for d in detections] == [
        ("PERSON_OR_HANDLE", 0, 4),
        ("PHONE_NUMBER", 32, 36),
    ]


def test_spans_repeated_in_the_window_overlap_are_merged_once(make_detector):
    text = "".join(f"{index:04d}" for index in range(10))
    # Sits in the two-token overlap of consecutive windows, so both windows decode it.
    overlapping = FakeSpan(8, 12, "private_email")
    detector, _ = make_detector({text: (overlapping,)}, window_tokens=4, stride_tokens=2)
    [detections] = detector.detect_batch([text])
    assert [(d.pii_type, d.start, d.end) for d in detections] == [("EMAIL_ADDRESS", 8, 12)]


def test_forwards_respect_the_row_and_token_budgets(make_detector):
    texts = ["".join(f"{index:04d}" for index in range(8)) for _ in range(6)]
    detector, model = make_detector({}, batch_size=3, window_tokens=8, stride_tokens=0, max_batch_tokens=16)
    detector.detect_batch(texts)
    # Eight-token windows under a 16-token budget leave room for two rows per forward, under the row cap of three.
    assert all(rows * length <= 16 and rows <= 3 for rows, length in model.forward_shapes)
    assert sum(rows for rows, _ in model.forward_shapes) == len(texts)


def test_blank_texts_are_scattered_back_and_order_is_kept(make_detector):
    first, second = "Bob here", "Eve there"
    detector, _ = make_detector(
        {first: (FakeSpan(0, 4, "private_person"),), second: (FakeSpan(0, 4, "private_person"),)}
    )
    results = detector.detect_batch([first, "", second, "   ", None])
    assert [len(group) for group in results] == [1, 0, 1, 0, 0]
    assert [group[0].value for group in results if group] == ["Bob ", "Eve "]


def test_stride_must_be_smaller_than_the_window():
    with pytest.raises(ValueError, match="stride_tokens"):
        PplxDetector(window_tokens=128, stride_tokens=128)
