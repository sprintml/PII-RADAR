"""OpenPII rows -> template rows: offset-exact upstream spans, same-persona name parts fused first."""

from __future__ import annotations

from collections.abc import Mapping

from ..openpii_corpus.privacy_mask import validated_mask
from .render import RawSpan, TemplateRow, render_spans
from .types import (OPENPII_GIVEN_LABELS, OPENPII_SURNAME_LABEL, TEMPLATE_VERSION, TEMPLATE_VERSION_V1,
                    TYPE_BY_OPENPII_LABEL, TYPE_BY_OPENPII_LABEL_V1)

SOURCE_OPENPII = "openpii"


def templatize_openpii(row: Mapping[str, object], row_idx: int, *,
                       version: int = TEMPLATE_VERSION) -> TemplateRow | str:
    """One upstream row to a template row, or a rejection code when its offsets are unusable.

    Labels outside the version's label map stay verbatim in `kept_pii` under their own label: v1 keeps the labels
    behind the v2 types (USERNAME, URL, JOBTITLE, ...) that way.
    """
    type_by_label = TYPE_BY_OPENPII_LABEL_V1 if version == TEMPLATE_VERSION_V1 else TYPE_BY_OPENPII_LABEL
    text = str(row["source_text"])
    mask = validated_mask(text, row.get("privacy_mask"))
    if isinstance(mask, str):
        return mask
    spans = [RawSpan(int(entry["start"]), int(entry["end"]), str(entry["label"]), int(entry.get("label_index") or 0))
             for entry in mask]
    rendered = render_spans(text, spans, lambda label: (type_by_label[label], False) if label in type_by_label
                            else (label, True), given_labels=OPENPII_GIVEN_LABELS,
                            surname_labels=frozenset({OPENPII_SURNAME_LABEL}))
    return TemplateRow(SOURCE_OPENPII, str(row.get("uid", row_idx)), row_idx, str(row.get("language", "")),
                       str(row.get("script", "")), **rendered)
