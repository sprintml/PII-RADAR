"""Presidio-based PII detector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import presidio_analyzer
import yaml
from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider

from .base import LabelMappedDetector, PIIDetection

DEFAULT_PRESIDIO_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "LOCATION",
    "DATE_TIME",
    "NRP",
    "URL",
    "US_SSN",
    "US_BANK_NUMBER",
    "US_DRIVER_LICENSE",
    "US_ITIN",
    "US_PASSPORT",
    "MEDICAL_LICENSE",
)

DEFAULT_SPACY_MODEL = "en_core_web_lg"

_PRESIDIO_DEFAULT_CONF = Path(presidio_analyzer.__file__).parent / "conf" / "default.yaml"


def _build_english_analyzer(spacy_model: str = DEFAULT_SPACY_MODEL) -> AnalyzerEngine:
    """Build an English analyzer from presidio's bundled default config, overriding only the model name.

    A minimal hand-written config would drop ``ner_model_configuration`` and with it ``FAC -> LOCATION``.
    """
    configuration = yaml.safe_load(_PRESIDIO_DEFAULT_CONF.read_text())
    configuration["models"] = [{"lang_code": "en", "model_name": spacy_model}]
    provider = NlpEngineProvider(nlp_configuration=configuration)
    nlp_engine = provider.create_engine()
    return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])


class PresidioDetector(LabelMappedDetector):
    """Detect PII spans with Microsoft Presidio (CPU, English spaCy)."""

    def __init__(
        self,
        analyzer: AnalyzerEngine | None = None,
        entities: Sequence[str] | None = None,
        spacy_model: str = DEFAULT_SPACY_MODEL,
        label_mapping: Mapping[str, str] | None = None,
        score_threshold: float | None = None,
    ) -> None:
        """Initialise Presidio; a ``score_threshold`` of None defers to the engine default (0, every span kept)."""
        if score_threshold is not None and not 0.0 <= score_threshold <= 1.0:
            raise ValueError(f"score_threshold must be in [0, 1], got {score_threshold!r}")
        self._analyzer = analyzer if analyzer is not None else _build_english_analyzer(spacy_model)
        self._entities = tuple(entities) if entities is not None else DEFAULT_PRESIDIO_ENTITIES
        self._init_labels(
            dict(label_mapping) if label_mapping is not None else {entity.upper(): entity for entity in self._entities}
        )
        self._score_threshold = score_threshold

    @property
    def name(self) -> str:
        return "presidio"

    @property
    def cache_key(self) -> str:
        """Include the threshold so datasets scrubbed at different cutoffs never share a fingerprint."""
        if self._score_threshold is None:
            return self.name
        return f"{self.name}:score_threshold={self._score_threshold:g}"

    @property
    def supported_entities(self) -> tuple[str, ...]:
        if self._label_mapping:
            return tuple(sorted(set(self._label_mapping.values())))
        return self._entities

    def _detect_one(self, text: str) -> list[PIIDetection]:
        results: list[RecognizerResult] = self._analyzer.analyze(
            text=text, entities=list(self._entities), language="en", score_threshold=self._score_threshold
        )
        return [
            detection
            for res in results
            if (detection := self._span(text, res.start, res.end, res.entity_type, res.score)) is not None
        ]

    def _detect_nonblank(self, texts: Sequence[str]) -> list[list[PIIDetection]]:
        return [self._detect_one(text) for text in texts]
