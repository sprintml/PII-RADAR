# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Sequence
from ..pii_detect.base import PIIDetection
from ..pii_detect.regen import REDACT_LABEL, STORED_COPY_PROBABILITY_CEILING
DETECTOR_NAME = 'regen'

def check_threshold(copy_thr: float) -> float:
    """A threshold the stored gate can answer for; above the ceiling the absent tokens' verdict is unknown."""
    if not 0.0 <= copy_thr <= STORED_COPY_PROBABILITY_CEILING:
        raise ValueError(f'copy threshold must lie in [0, {STORED_COPY_PROBABILITY_CEILING}], got {copy_thr}')
    return float(copy_thr)

def gated_detections(text: str, gate: Sequence[GateTriple], copy_thr: float, *, detector_name: str=DETECTOR_NAME) -> list[PIIDetection]:
    check_threshold(copy_thr)
    runs: list[list[GateTriple]] = []
    for triple in gate:
        if triple[2] >= copy_thr:
            continue
        if runs and triple[0] <= runs[-1][-1][1]:
            runs[-1].append(triple)
        else:
            runs.append([triple])
    detections: list[PIIDetection] = []
    for run in runs:
        start, end = (run[0][0], max((token_end for _, token_end, _ in run)))
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start >= end:
            continue
        detections.append(PIIDetection(pii_type=REDACT_LABEL, value=text[start:end], start=start, end=end, score=1.0 - min((probability for _, _, probability in run)), detector_name=detector_name))
    return detections
