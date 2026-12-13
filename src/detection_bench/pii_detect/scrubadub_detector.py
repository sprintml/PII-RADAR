"""Scrubadub-based PII detector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import scrubadub

from .base import LabelMappedDetector, PIIDetection

# Filth types of scrubadub 2.x's default en_US detectors. Name/address detection needs the
# spacy/stanford plugins, so this baseline is deliberately names-blind.
DEFAULT_SCRUBADUB_LABEL_MAPPING: dict[str, str] = {
    "EMAIL": "EMAIL_ADDRESS",
    "PHONE": "PHONE_NUMBER",
    "SOCIAL_SECURITY_NUMBER": "US_SSN",
    "CREDIT_CARD": "CREDIT_CARD",
    "CREDENTIAL": "CREDENTIAL",
    "URL": "URL",
    "TWITTER": "USERNAME",
    # Types below only fire outside the default en_US set (other locales/plugins).
    "POSTALCODE": "ZIP_CODE",
    "ADDRESS": "LOCATION",
    "SKYPE": "USERNAME",
    "NAME": "PERSON",
}


class ScrubadubDetector(LabelMappedDetector):
    """Detect PII spans with scrubadub (CPU, rule-based)."""

    default_label_mapping = DEFAULT_SCRUBADUB_LABEL_MAPPING

    def __init__(
        self,
        label_mapping: Mapping[str, str] | None = None,
        locale: str = "en_US",
    ) -> None:
        """Initialise scrubadub with the region-specific detectors for ``locale``."""
        self._scrubber = scrubadub.Scrubber(locale=locale)
        self._init_labels(label_mapping)

    @property
    def name(self) -> str:
        return "scrubadub"

    @property
    def supported_entities(self) -> tuple[str, ...]:
        """Entities the loaded detectors can actually emit, so unreachable mapping entries are not advertised."""
        loaded_types = {
            detector.filth_cls.type.upper() for detector in self._scrubber._detectors.values()
        }
        return tuple(sorted({self._label_mapping.get(t, t) for t in loaded_types}))

    def _detect_one(self, text: str) -> list[PIIDetection]:
        return [
            detection
            for filth in self._scrubber.iter_filth(text)
            if (detection := self._span(text, filth.beg, filth.end, filth.type)) is not None
        ]

    def _detect_nonblank(self, texts: Sequence[str]) -> list[list[PIIDetection]]:
        return [self._detect_one(text) for text in texts]
