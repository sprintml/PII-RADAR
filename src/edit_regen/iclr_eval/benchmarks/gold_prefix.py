# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
import re
from .registry import SPEC_BY_NAME
MAX_LABEL_CHARS = 40
LABEL_PREFIX_RE = re.compile(f'^[^\\d:：\\n]{{1,{MAX_LABEL_CHARS}}}?[:：][ \\t]+(?=\\S)')
SPANS_KEY = 'spans'
START_KEY = 'start'
END_KEY = 'end'
VALUE_KEY = 'value'

def label_prefix_length(value: str) -> int:
    """Characters of the ``Label: `` prefix in front of the value proper, 0 when there is none."""
    match = LABEL_PREFIX_RE.match(value)
    return match.end() if match is not None else 0

def strip_span_prefix(span: Mapping[str, object]) -> Mapping[str, object]:
    """The span with its label prefix cut off (start moved forward, value shortened); the span itself when none."""
    value = str(span.get(VALUE_KEY) or '')
    cut = label_prefix_length(value)
    if cut == 0 or span.get(START_KEY) is None:
        return span
    return {**span, START_KEY: int(span[START_KEY]) + cut, VALUE_KEY: value[cut:]}

def strips_label_prefix(benchmark: str) -> bool:
    """Whether the benchmark's spec asks for label prefixes to be stripped from its gold spans."""
    spec = SPEC_BY_NAME.get(benchmark)
    return spec is not None and spec.strip_label_prefix

def strip_record_prefixes(record: Mapping[str, object], benchmark: str) -> Mapping[str, object]:
    """The record with every gold span's label prefix stripped when `benchmark` asks for it; the record as-is otherwise."""
    if not strips_label_prefix(benchmark):
        return record
    spans = record.get(SPANS_KEY)
    if not spans:
        return record
    stripped = [strip_span_prefix(span) for span in spans]
    if all((new is old for new, old in zip(stripped, spans))):
        return record
    return {**record, SPANS_KEY: stripped}
