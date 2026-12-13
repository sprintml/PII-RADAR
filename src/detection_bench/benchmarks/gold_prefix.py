"""Strip the field label a benchmark's gold span carries in front of the value.

Privasis-Zero annotates the ``Label: value`` string of a profile field rather than the value alone -- ``Date of
Birth: 1959-06-20`` for a date of birth, ``NATIONAL ID: 63-047829L47`` for an identifier, ``Age: 64`` even for the
span it files under ``date_of_birth``. A scrubber never edits the label, so on the aligned track such a span can only
ever be partially covered, and on the value track the whole string vanishes as soon as one character of the value is
edited. Both tracks judge the value once the label is cut off, which is what `strip_record_prefixes` does for every
benchmark whose spec sets ``strip_label_prefix``.

A prefix is a run of at most `MAX_LABEL_CHARS` characters without digits, colons or line breaks, closed by a colon
(ASCII or full-width) and at least one blank, with something left after it. The no-digit rule keeps clock times
(``12:30 PM``) and URL schemes (no blank after ``https:``) whole; a label without a colon (``Aadhaar Card No. 4382
7610 2958``) is out of reach and stays as annotated.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from .registry import SPEC_BY_NAME

MAX_LABEL_CHARS = 40
LABEL_PREFIX_RE = re.compile(rf"^[^\d:：\n]{{1,{MAX_LABEL_CHARS}}}?[:：][ \t]+(?=\S)")
SPANS_KEY = "spans"
START_KEY = "start"
END_KEY = "end"
VALUE_KEY = "value"


def label_prefix_length(value: str) -> int:
    """Characters of the ``Label: `` prefix in front of the value proper, 0 when there is none."""
    match = LABEL_PREFIX_RE.match(value)
    return match.end() if match is not None else 0


def strip_span_prefix(span: Mapping[str, object]) -> Mapping[str, object]:
    """The span with its label prefix cut off (start moved forward, value shortened); the span itself when none."""
    value = str(span.get(VALUE_KEY) or "")
    cut = label_prefix_length(value)
    if cut == 0 or span.get(START_KEY) is None:
        return span
    return {**span, START_KEY: int(span[START_KEY]) + cut, VALUE_KEY: value[cut:]}  # type: ignore[call-overload]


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
    stripped = [strip_span_prefix(span) for span in spans]  # type: ignore[union-attr]
    if all(new is old for new, old in zip(stripped, spans)):  # type: ignore[arg-type]
        return record
    return {**record, SPANS_KEY: stripped}
