"""Re-derive each gold span's evaluation label from the label its source dataset gave it.

The exported `documents.jsonl` carries the evaluation label the taxonomy produced at export time, and every scrub
output copies those gold spans. A taxonomy change therefore never reaches the files the eval reads: pii-masking-300k's
generic ``DATE`` spans were exported as DOB because the 300k label map inherited the corpus rule that every DATE is
a birthdate, and re-exporting the benchmark would leave seventeen scrub outputs folding meeting dates into DOB. So
the label is recomputed on every read from `source_label`, through the same `eval_label` the exporter uses; a span
without a `source_label` (synthetic test records) and a record of an unknown benchmark are left as they are.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from .gold_prefix import SPANS_KEY
from .labels import eval_label
from .registry import SPEC_BY_NAME

LABEL_KEY = "label"
SOURCE_LABEL_KEY = "source_label"
SECTION_KEY = "section"
# Change class of `relabel_record`, keyed by the new label like the `gold_anchor` change classes.
RELABELLED = "relabelled"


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


def relabel_record(
    record: Mapping[str, object], benchmark: str
) -> tuple[Mapping[str, object], Counter[tuple[str, str]]]:
    """`(record, changes)`: the record with every gold span relabelled, and `(new_label, RELABELLED)` counts.

    The record itself comes back when no span changes.
    """
    changes: Counter[tuple[str, str]] = Counter()
    spec = SPEC_BY_NAME.get(benchmark)
    spans: Sequence[Mapping[str, object]] = record.get(SPANS_KEY) or ()  # type: ignore[assignment]
    if spec is None or not spans:
        return record, changes
    relabelled = [relabel_span(span, spec.taxonomy_key) for span in spans]
    for new, old in zip(relabelled, spans):
        if new is not old:
            changes[(str(new[LABEL_KEY]), RELABELLED)] += 1
    if not changes:
        return record, changes
    return {**record, SPANS_KEY: relabelled}, changes
