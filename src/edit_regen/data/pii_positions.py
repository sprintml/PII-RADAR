"""Helpers for locating inserted PII in tokenized synthetic text."""

import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple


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


def normalize_pii_positions(value: Any) -> Dict[str, List[int]]:
    """Normalize mappings and Arrow map values to plain token-position lists."""
    if isinstance(value, Mapping):
        items = value.items()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = value
    else:
        raise ValueError("pii_positions must be a mapping")

    normalized: Dict[str, List[int]] = {}
    try:
        for raw_key, raw_positions in items:
            if not isinstance(raw_positions, Sequence) or isinstance(
                raw_positions, (str, bytes)
            ):
                raise ValueError("PII token positions must be integer sequences")
            positions = []
            for raw_position in raw_positions:
                if isinstance(raw_position, bool) or not isinstance(raw_position, int):
                    raise ValueError("PII token positions must contain integers")
                positions.append(int(raw_position))
            normalized[str(raw_key)] = sorted(set(positions))
    except (TypeError, ValueError) as error:
        if isinstance(error, ValueError) and str(error).startswith("PII token"):
            raise
        raise ValueError("pii_positions must contain key-position pairs") from error
    return normalized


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


def token_positions_for_spans(
    offset_mapping: Sequence[Offset],
    spans_by_key: Mapping[str, Sequence[CharacterSpan]],
) -> Dict[str, List[int]]:
    """Map character spans to indices of every overlapping token.

    Unlike :func:`token_positions_for_pii_spans` the key set comes from the
    supplied spans, so external annotation vocabularies can be aligned without
    being projected onto the synthetic :data:`PII_KEYS`.
    """

    return {
        str(key): sorted(
            {
                token_index
                for token_index, (token_start, token_end) in enumerate(offset_mapping)
                for span_start, span_end in spans
                if token_start < span_end and token_end > span_start
            }
        )
        for key, spans in spans_by_key.items()
    }


def token_positions_for_pii_spans(
    offset_mapping: Sequence[Offset],
    pii_spans: Mapping[str, Sequence[CharacterSpan]],
) -> Dict[str, List[int]]:
    """Map PII character spans to indices of overlapping input tokens."""

    return token_positions_for_spans(
        offset_mapping,
        {pii_key: pii_spans.get(pii_key, ()) for pii_key in PII_KEYS},
    )
