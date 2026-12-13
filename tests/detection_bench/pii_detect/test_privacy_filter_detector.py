"""Tests for the opf-backed PrivacyFilterDetector (no GPU or network needed)."""

from dataclasses import dataclass

import pytest
import torch

from src.detection_bench.pii_detect.privacy_filter_detector import PrivacyFilterDetector, _batched_logits, _replay_model


@dataclass(frozen=True)
class FakeSpan:
    label: str
    start: int
    end: int


@dataclass(frozen=True)
class FakePrediction:
    """Stands in for opf's PredictionResult: the text the spans refer to, the spans, and the round-trip flag."""

    text: str
    spans: tuple[FakeSpan, ...]
    decoded_mismatch: bool


@pytest.fixture
def make_detector(monkeypatch):
    """A detector whose batched opf prediction returns canned spans keyed by input text.

    Like the real path, the prediction's ``text`` echoes the input unless a decoded-text override is
    registered for it (the tokenizer round-trip mismatch case), and blank texts get no prediction.
    """

    def _make(
        spans_by_text: dict[str, tuple[FakeSpan, ...]],
        decoded_text_by_text: dict[str, str] | None = None,
    ) -> tuple[PrivacyFilterDetector, list[str]]:
        decoded_by_text = decoded_text_by_text or {}
        calls: list[str] = []

        def fake_predict_batch(self, texts):
            calls.extend(text for text in texts if text.strip())
            return [
                FakePrediction(decoded_by_text.get(text, text), spans_by_text.get(text, ()), text in decoded_by_text)
                if text.strip()
                else None
                for text in texts
            ]

        monkeypatch.setattr(PrivacyFilterDetector, "__init__", _fake_init)
        monkeypatch.setattr(PrivacyFilterDetector, "_predict_batch", fake_predict_batch)
        return PrivacyFilterDetector(), calls

    def _fake_init(self) -> None:
        from src.detection_bench.pii_detect.privacy_filter_detector import (
            DEFAULT_PRIVACY_FILTER_LABEL_MAPPING,
        )

        self._label_mapping = dict(DEFAULT_PRIVACY_FILTER_LABEL_MAPPING)
        self._warned_labels = set()
        self._warned_decoded_mismatch = False

    return _make


def test_spans_convert_to_mapped_detections(make_detector):
    text = "Alice lives at 1 Main St."
    detector, _ = make_detector({text: (FakeSpan("private_person", 0, 5), FakeSpan("private_address", 15, 24))})
    [detections] = detector.detect_batch([text])
    assert [(d.pii_type, d.value, d.start, d.end) for d in detections] == [
        ("PERSON", "Alice", 0, 5),
        ("LOCATION", "1 Main St", 15, 24),
    ]
    assert all(d.detector_name == "privacy_filter" and d.score == 1.0 for d in detections)


def test_unmapped_label_kept_uppercased(make_detector):
    text = "code XYZZY here"
    detector, _ = make_detector({text: (FakeSpan("new_category", 5, 10),)})
    [detections] = detector.detect_batch([text])
    assert detections[0].pii_type == "NEW_CATEGORY"
    assert "NEW_CATEGORY" in detector._warned_labels


def test_blank_texts_yield_empty_and_skip_opf(make_detector):
    detector, calls = make_detector({})
    assert detector.detect_batch(["", "   ", None]) == [[], [], []]
    assert calls == []


def test_order_preserved_across_batch(make_detector):
    first, second = "Bob here", "Eve there"
    detector, calls = make_detector(
        {
            first: (FakeSpan("private_person", 0, 3),),
            second: (FakeSpan("private_person", 0, 3),),
        }
    )
    results = detector.detect_batch([first, second])
    assert [dets[0].value for dets in results] == ["Bob", "Eve"]
    assert calls == [first, second]


def test_invalid_offsets_dropped(make_detector):
    text = "short"
    detector, _ = make_detector(
        {
            text: (
                FakeSpan("private_person", -1, 3),
                FakeSpan("private_person", 3, 3),
                FakeSpan("private_person", 2, 99),
                FakeSpan("private_person", 0, 5),
            )
        }
    )
    [detections] = detector.detect_batch([text])
    assert [(d.start, d.end) for d in detections] == [(0, 5)]


def test_value_matches_text_slice(make_detector):
    text = "mail me at a@b.com now"
    detector, _ = make_detector({text: (FakeSpan("private_email", 11, 18),)})
    [detections] = detector.detect_batch([text])
    assert detections[0].value == text[11:18] == "a@b.com"


def test_resolve_checkpoint_explicit_wins_then_env(monkeypatch):
    # The env-var path must return the actual value (not None) so cache_key reflects
    # which checkpoint is loaded; opf resolves model= and OPF_CHECKPOINT identically.
    from src.detection_bench.pii_detect.privacy_filter_detector import _resolve_checkpoint

    monkeypatch.setenv("OPF_CHECKPOINT", "/env/ckpt")
    assert _resolve_checkpoint("/explicit/ckpt") == "/explicit/ckpt"
    assert _resolve_checkpoint(None) == "/env/ckpt"


def test_decoded_mismatch_uses_decoded_text(make_detector, caplog):
    # Upstream bases spans on the decoded text when the input does not round-trip;
    # the wrapper must slice values and mask against that same decoded text.
    original = "call Bob� now"
    decoded = "call Bob now"
    detector, _ = make_detector(
        {original: (FakeSpan("private_person", 5, 8),)},
        decoded_text_by_text={original: decoded},
    )
    with caplog.at_level("WARNING"):
        [detections] = detector.detect_batch([original])
    assert detections[0].value == decoded[5:8] == "Bob"
    assert detector._warned_decoded_mismatch
    assert any("decoded text" in rec.message for rec in caplog.records)
    [scrubbed] = detector.scrub_batch([original])
    assert scrubbed == "call [MASKED_PERSON] now"


# The device the fake runtime runs on; tests need no GPU.
CPU = torch.device("cpu")


@dataclass(frozen=True)
class FakeRuntime:
    """The two fields of opf's InferenceRuntime that the batched forward reads, plus a model."""

    model: object
    device: torch.device = CPU
    pad_token_id: int = 0


def test_batched_logits_strip_padding_and_keep_order():
    # The model echoes each token id as its one logit, so a row's logits show which window and positions it holds.
    runtime = FakeRuntime(model=lambda tokens, attention_mask: tokens.unsqueeze(-1).float())
    logits = _batched_logits(runtime, [(5, 6, 7), (8,)])
    assert [row.squeeze(-1).tolist() for row in logits] == [[5.0, 6.0, 7.0], [8.0]]


def test_replay_model_returns_windows_in_order_and_checks_length():
    forward = _replay_model([torch.zeros(2, 3), torch.ones(1, 3)])
    assert forward(torch.zeros(1, 2), attention_mask=None).shape == (1, 2, 3)
    with pytest.raises(ValueError, match="replayed logits cover 1 tokens"):
        forward(torch.zeros(1, 4), attention_mask=None)
