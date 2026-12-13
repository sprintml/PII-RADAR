"""Piiranha-v1 (mDeBERTa-v3) PII detector.

The model was trained at 256 tokens although ``max_position_embeddings`` is 512, so
``model_max_length`` is pinned to 256 and ``stride`` is passed so the NER pipeline covers the document.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from transformers.pipelines import pipeline

from .base import LabelMappedDetector, PIIDetection, merge_overlapping_detections, split_device

DEFAULT_PIIRANHA_MODEL = "iiiorg/piiranha-v1-detect-personal-information"
# Model card context length, including special tokens.
PIIRANHA_WINDOW_TOKENS = 256
PIIRANHA_STRIDE_TOKENS = 64

# Keys are the model's id2label types after stripping the I- prefix.
DEFAULT_PIIRANHA_LABEL_MAPPING: dict[str, str] = {
    "ACCOUNTNUM": "ACCOUNT_NUMBER",
    "BUILDINGNUM": "LOCATION",
    "CITY": "LOCATION",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "DATEOFBIRTH": "DATE_OF_BIRTH",
    "DRIVERLICENSENUM": "DRIVERS_LICENSE",
    "EMAIL": "EMAIL_ADDRESS",
    "GIVENNAME": "PERSON",
    "IDCARDNUM": "NATIONAL_ID",
    "PASSWORD": "PASSWORD",
    "SOCIALNUM": "SSN",
    "STREET": "LOCATION",
    "SURNAME": "PERSON",
    "TAXNUM": "NATIONAL_ID",
    "TELEPHONENUM": "PHONE_NUMBER",
    "USERNAME": "USERNAME",
    "ZIPCODE": "LOCATION",
}

_BIO_PREFIXES = ("B-", "I-", "E-", "S-")


def strip_piiranha_label(raw_label: str) -> str:
    """Turn ``I-EMAIL`` / ``EMAIL`` into the canonical model type ``EMAIL``."""
    upper = raw_label.upper()
    for prefix in _BIO_PREFIXES:
        if upper.startswith(prefix):
            return upper[len(prefix) :]
    return upper


def _spans_per_text(raw_output: object, n_texts: int) -> list[list[Mapping[str, object]]]:
    """One span list per text; a single-text pipeline call returns a flat list, a batch call a list of lists."""
    batches = list(raw_output)  # type: ignore[call-overload]
    if n_texts == 1:
        if batches and isinstance(batches[0], dict):
            return [batches]
        return [list(batches[0]) if batches and isinstance(batches[0], list) else []]
    return [list(batch) if isinstance(batch, list) else [] for batch in batches]


class PiiranhaDetector(LabelMappedDetector):
    """Detect PII spans with the Piiranha-v1 token classifier."""

    default_label_mapping = DEFAULT_PIIRANHA_LABEL_MAPPING

    def __init__(
        self,
        model_name: str = DEFAULT_PIIRANHA_MODEL,
        label_mapping: Mapping[str, str] | None = None,
        device: str | None = None,
        batch_size: int = 32,
        window_tokens: int = PIIRANHA_WINDOW_TOKENS,
        stride_tokens: int = PIIRANHA_STRIDE_TOKENS,
    ) -> None:
        """Load Piiranha; `window_tokens` is the sequence length per window and `stride_tokens` the window overlap."""
        kind, index = split_device(device)
        self._batch_size = batch_size
        self._model_name = model_name
        self._window_tokens = window_tokens
        self._stride_tokens = stride_tokens
        # `transformers.pipeline` takes -1 for the CPU, otherwise a CUDA index.
        self._pipeline = pipeline(
            "token-classification",
            model=model_name,
            aggregation_strategy="simple",
            device=-1 if kind == "cpu" else index or 0,
        )
        self._pipeline.tokenizer.model_max_length = window_tokens
        self._init_labels(label_mapping)

    @property
    def name(self) -> str:
        return "piiranha"

    @property
    def cache_key(self) -> str:
        return f"{self.name}:{self._model_name}:w{self._window_tokens}:s{self._stride_tokens}"

    def _detections(self, text: str, raw_results: Sequence[Mapping[str, object]]) -> list[PIIDetection]:
        dets: list[PIIDetection] = []
        for res in raw_results:
            entity_group = res.get("entity_group")
            type_name = strip_piiranha_label(str(entity_group if entity_group is not None else res.get("entity") or ""))
            if not type_name or type_name == "O":
                continue
            detection = self._span(text, res.get("start", -1), res.get("end", -1), type_name, res.get("score", 0.0))
            if detection is not None:
                dets.append(detection)
        return merge_overlapping_detections(text, dets)

    def _detect_nonblank(self, texts: Sequence[str]) -> list[list[PIIDetection]]:
        raw_output = self._pipeline(list(texts), batch_size=self._batch_size, stride=self._stride_tokens)
        spans_per_text = _spans_per_text(raw_output, len(texts))
        return [self._detections(text, raw_results) for text, raw_results in zip(texts, spans_per_text)]
