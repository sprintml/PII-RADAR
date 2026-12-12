"""Helpers for locating inserted PII in tokenized synthetic text.

Ported verbatim from ``src/onion_scrub/data/pii_positions.py``.
"""

import re
from typing import Dict, List, Mapping, Sequence, Tuple


PII_PLACEHOLDER_KEYS = {
    "[NAME]": "name",
    "[EMAIL]": "email",
    "[PHONE]": "phone_number",
    "[IP]": "ip_address",
    "[CREDIT_CARD]": "credit_card|number",
}
PII_KEYS = tuple(PII_PLACEHOLDER_KEYS.values())

CharacterSpan = Tuple[int, int]
Offset = Tuple[int, int]

_PLACEHOLDER_PATTERN = re.compile(r"\[[A-Z_]+\]")


def replace_placeholders_with_spans(
    template: str,
    replacements: Mapping[str, str],
) -> Tuple[str, Dict[str, List[CharacterSpan]]]:
    """Replace known placeholders and record each inserted PII character span.

    Spans are collected while constructing the result rather than by searching
    the filled text. This keeps positions unambiguous when a PII value also
    occurs as ordinary text or when a placeholder is repeated.
    """

    chunks: List[str] = []
    pii_spans: Dict[str, List[CharacterSpan]] = {key: [] for key in PII_KEYS}
    template_cursor = 0
    output_length = 0

    for match in _PLACEHOLDER_PATTERN.finditer(template):
        placeholder = match.group(0)
        if placeholder not in replacements:
            continue

        prefix = template[template_cursor : match.start()]
        replacement = replacements[placeholder]
        chunks.extend((prefix, replacement))
        output_length += len(prefix)

        pii_key = PII_PLACEHOLDER_KEYS.get(placeholder)
        if pii_key is not None:
            pii_spans[pii_key].append((output_length, output_length + len(replacement)))

        output_length += len(replacement)
        template_cursor = match.end()

    chunks.append(template[template_cursor:])
    return "".join(chunks), pii_spans


def token_positions_for_pii_spans(
    offset_mapping: Sequence[Offset],
    pii_spans: Mapping[str, Sequence[CharacterSpan]],
) -> Dict[str, List[int]]:
    """Map PII character spans to indices of overlapping input tokens."""

    positions: Dict[str, List[int]] = {}
    for pii_key in PII_KEYS:
        token_indices = {
            token_index
            for token_index, (token_start, token_end) in enumerate(offset_mapping)
            for span_start, span_end in pii_spans.get(pii_key, ())
            if token_start < span_end and token_end > span_start
        }
        positions[pii_key] = sorted(token_indices)
    return positions
