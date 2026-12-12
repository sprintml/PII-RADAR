# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections import Counter
from .gold_prefix import SPANS_KEY
from .labels import eval_label
from .registry import SPEC_BY_NAME
LABEL_KEY = 'label'
SOURCE_LABEL_KEY = 'source_label'
SECTION_KEY = 'section'
RELABELLED = 'relabelled'

def relabel_span(span: Mapping[str, object], taxonomy_key: str) -> Mapping[str, object]:
    """The span under the label the current taxonomy gives its `source_label`; the span itself when unchanged."""
    source_label = span.get(SOURCE_LABEL_KEY)
    if not source_label:
        return span
    section = span.get(SECTION_KEY)
    label = eval_label(taxonomy_key, str(source_label), section=str(section) if section is not None else None)
    if label == span.get(LABEL_KEY):
        return span
    return {**span, LABEL_KEY: label}

def relabel_record(record: Mapping[str, object], benchmark: str) -> tuple[Mapping[str, object], Counter[tuple[str, str]]]:
    """`(record, changes)`: the record with every gold span relabelled, and `(new_label, RELABELLED)` counts.

    The record itself comes back when no span changes.
    """
    changes: Counter[tuple[str, str]] = Counter()
    spec = SPEC_BY_NAME.get(benchmark)
    spans: Sequence[Mapping[str, object]] = record.get(SPANS_KEY) or ()
    if spec is None or not spans:
        return (record, changes)
    relabelled = [relabel_span(span, spec.taxonomy_key) for span in spans]
    for new, old in zip(relabelled, spans):
        if new is not old:
            changes[str(new[LABEL_KEY]), RELABELLED] += 1
    if not changes:
        return (record, changes)
    return ({**record, SPANS_KEY: relabelled}, changes)
